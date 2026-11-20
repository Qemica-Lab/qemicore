//! Complex moving-metric response using actual supplied HF/KS operators.
//!
//! Differentiates a stationary state in complete square frames. The caller
//! supplies explicit overlap and fixed-density Fock derivatives, including all
//! operator/basis/quadrature motion. No integral or geometry assembly is inferred.
//! The gauge has no occupied/occupied or virtual/virtual unitary rotation; it is
//! not a derivative of the canonical eigenvectors. Rank/occupation crossings,
//! frequency/spin-flip response and physical/stability certificates are excluded.
use super::{
    C, Ctx, FockResponse, Matrix, Problem, Result, TwoElectron, algebra, combine, h, invalid,
    rounded, scaled,
};
pub use super::{Reference, Settings};

/// Explicit derivatives with respect to one common real path parameter.
#[derive(Clone, Copy)]
pub struct Perturbation<'a> {
    /// Exactly Hermitian derivative of the common overlap metric.
    pub overlap: &'a Matrix<C>,
    /// Fixed-one-spin-density derivative of each complete physical Fock.
    /// Include explicit interaction and contribution motion here, not density
    /// relaxation. Different spin drives are allowed in the shared constraint.
    pub fock_explicit: [&'a Matrix<C>; 2],
}

/// Derivatives for one occupied-first spin frame.
#[derive(Debug)]
pub struct Channel {
    /// Complete coefficient-frame derivative in the metric-transport gauge.
    pub coefficients: Matrix<C>,
    /// Physical one-spin density derivative, including overlap transport.
    pub density: Matrix<C>,
    /// Total covariant common-basis Fock derivative, explicit plus induced.
    pub fock: Matrix<C>,
    /// Derivative of C†FC in the transported frame, not canonical eigenvalues.
    pub mo_fock: Matrix<C>,
}

/// Read-only response, with output storage charged for its full lifetime.
#[derive(Debug)]
pub struct Response {
    channels: [Channel; 2],
    iterations: usize,
    residual: f64,
    _storage: Ctx,
}
impl Response {
    /// Alpha and beta derivatives. Sum densities for the spin-summed derivative.
    pub fn channels(&self) -> &[Channel; 2] {
        &self.channels
    }
    /// Native GMRES iteration count.
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    /// True relative orbital-equation residual, not an energy-error bound.
    pub fn residual(&self) -> f64 {
        self.residual
    }
}

/// Retained quota for eight complex matrices and fixed metadata, in MiB classes.
///
/// # Errors
/// Refuses zero dimension and checked byte/address-space overflow.
pub fn output_bytes(n: usize) -> Result<u64> {
    rounded(
        qemicore_tensor::operator::matrix_bytes::<C>(n)?
            .checked_mul(8)
            .and_then(|v| v.checked_add(4096)),
    )
}
fn regions(n: usize, callback: u64, settings: Settings) -> Result<[u64; 4]> {
    let [_, solver, provider, xc] = super::regions(n, 1, callback, settings)?;
    let extra = qemicore_tensor::operator::matrix_bytes::<C>(n)?.checked_mul(32);
    Ok([
        output_bytes(n)?,
        rounded(extra.and_then(|v| solver.checked_add(v)))?,
        provider,
        xc,
    ])
}
/// Independently parent-funded output, solver, provider and callback quota.
/// `callback` is the captured kernel response estimate, zero for HF; every
/// region is at least one MiB. Input/provider persistent storage is additional.
/// Retained callback/provider context clones retain their parent charges.
///
/// # Errors
/// Refuses invalid dimensions and checked byte/address-space overflow.
pub fn workspace_bytes(n: usize, callback: u64, settings: Settings) -> Result<u64> {
    regions(n, callback, settings)?
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("directional response workspace overflow"))
}

fn validate(ctx: &Ctx, reference: Reference<'_>, p: Perturbation<'_>) -> Result<()> {
    // Borrowed inputs are validated without cloning whole derivative matrices.
    algebra::validate_inputs(ctx, reference, std::slice::from_ref(p.overlap))?;
    let n = reference.overlap.rows();
    if reference.coefficients.iter().any(|c| c.cols() != n) {
        return Err(invalid(
            "directional response requires complete square frames",
        ));
    }
    for v in p.fock_explicit {
        algebra::validate_output(ctx, v, n, false)?;
    }
    Ok(())
}

/// Differentiate a full-rank complex restricted/unrestricted stationary state.
/// Reuses native complex signed-density J/K/XC actions and real-linear GMRES.
/// The metric connection U+U†=-C†S'C preserves normalization. Its induced Fock
/// enters the orbital drive before occupied/virtual relaxation; nothing is
/// double-counted as an explicit derivative. Full noncanonical Fock blocks are
/// used without divisions inside degenerate occupied/virtual spaces.
///
/// In the restricted constraint both spins have the same frame derivative;
/// spin-asymmetric drives/kernels make the *sum* of transported occupied/virtual
/// Fock derivatives vanish, not necessarily each spin separately. Common
/// Hamiltonian, fixed linear provider and consistent explicit derivatives remain
/// caller assertions. This is not an automatic molecular gradient driver.
///
/// # Errors
/// Refuses malformed/non-Hermitian inputs, incomplete/nonorthonormal/nonstationary
/// frames, invalid kernel metadata/outputs, failed true-residual convergence,
/// nonfinite arithmetic, cancellation or insufficient memory, without partial output.
pub fn run(
    ctx: &Ctx,
    reference: Reference<'_>,
    perturbation: Perturbation<'_>,
    interaction: &dyn TwoElectron<Value = C>,
    kernel: Option<&dyn FockResponse<C>>,
    settings: Settings,
) -> Result<Response> {
    validate(ctx, reference, perturbation)?;
    let exchange = kernel.map_or(1., crate::fock::FockContribution::exact_exchange);
    if !exchange.is_finite() || !(0. ..=1.).contains(&exchange) {
        return Err(invalid("exact exchange must be finite and in [0,1]"));
    }
    let callback = kernel.map_or(Ok(0), FockResponse::response_workspace_bytes)?;
    let n = reference.overlap.rows();
    ctx.memory()
        .check(workspace_bytes(n, callback, settings)?)?;
    let [out, own, provider, xc] = regions(n, callback, settings)?;
    let storage = ctx
        .child("cpks/complex/directional/output")
        .reserve_memory(out)?;
    let work = ctx
        .child("cpks/complex/directional/solver")
        .reserve_memory(own)?;
    let provider = ctx
        .child("cpks/complex/directional/provider")
        .reserve_memory(provider)?;
    let callback_ctx = ctx
        .child("cpks/complex/directional/callback")
        .reserve_memory(xc)?;
    let problem = Problem::new(
        &work,
        reference,
        interaction,
        kernel,
        &provider,
        &callback_ctx,
        exchange,
    )?;
    let zero = [Matrix::square(n), Matrix::square(n)];
    problem.induced(zero.each_ref(), true)?;
    let (mut u, drive) = transport(&problem, reference, perturbation)?;
    let rhs = problem.pack(&drive)?;
    let (rotation, iterations, residual) =
        super::super::gmres::solve(&work, &rhs, &problem.diagonal()?, |v| problem.apply(v))?;
    let rotation = problem.unpack(&rotation)?;
    for s in 0..2 {
        for i in 0..reference.occupied[s] {
            for a in reference.occupied[s]..n {
                let k = rotation[s].get(a - reference.occupied[s], i);
                u[s].set(a, i, u[s].get(a, i) - k);
                u[s].set(i, a, u[s].get(i, a) + k.conj());
            }
        }
    }
    let channels = finish(&problem, reference, perturbation, &u)?;
    ctx.check_cancelled()?;
    Ok(Response {
        channels,
        iterations,
        residual,
        _storage: storage,
    })
}

fn density_derivative(
    ctx: &Ctx,
    c: &Matrix<C>,
    dc: &Matrix<C>,
    occupied: usize,
) -> Result<Matrix<C>> {
    let co = algebra::columns(c, 0, occupied);
    let dco = algebra::columns(dc, 0, occupied);
    algebra::hermitian_sum(ctx, &h::matmul(ctx, &dco, &h::adjoint(ctx, &co)?)?)
}

fn transport(
    problem: &Problem<'_>,
    r: Reference<'_>,
    p: Perturbation<'_>,
) -> Result<([Matrix<C>; 2], [Matrix<C>; 2])> {
    let ctx = problem.ctx;
    let u = [
        scaled(&h::congruence(ctx, p.overlap, r.coefficients[0])?, -0.5)?,
        scaled(&h::congruence(ctx, p.overlap, r.coefficients[1])?, -0.5)?,
    ];
    let metric_density = |s| {
        density_derivative(
            ctx,
            r.coefficients[s],
            &h::matmul(ctx, r.coefficients[s], &u[s])?,
            r.occupied[s],
        )
    };
    let dp = [metric_density(0)?, metric_density(1)?];
    let induced = problem.induced(dp.each_ref(), false)?;
    let drive = |s: usize| -> Result<Matrix<C>> {
        let f = h::congruence(ctx, r.fock[s], r.coefficients[s])?;
        let df = combine(p.fock_explicit[s], &induced[s], 1.)?;
        let moving = algebra::hermitian_sum(ctx, &h::matmul(ctx, &f, &u[s])?)?;
        let derivative = combine(&h::congruence(ctx, &df, r.coefficients[s])?, &moving, 1.)?;
        let occ = r.occupied[s];
        let mut out = Matrix::zeros(derivative.rows() - occ, occ);
        for i in 0..occ {
            for a in occ..derivative.rows() {
                out.set(a - occ, i, derivative.get(a, i));
            }
        }
        Ok(out)
    };
    let blocks = [drive(0)?, drive(1)?];
    Ok((u, blocks))
}

fn finish(
    problem: &Problem<'_>,
    r: Reference<'_>,
    p: Perturbation<'_>,
    u: &[Matrix<C>; 2],
) -> Result<[Channel; 2]> {
    let ctx = problem.ctx;
    let dc = [
        h::matmul(ctx, r.coefficients[0], &u[0])?,
        h::matmul(ctx, r.coefficients[1], &u[1])?,
    ];
    let dp = [
        density_derivative(ctx, r.coefficients[0], &dc[0], r.occupied[0])?,
        density_derivative(ctx, r.coefficients[1], &dc[1], r.occupied[1])?,
    ];
    let induced = problem.induced(dp.each_ref(), false)?;
    let mut channels = Vec::with_capacity(2);
    for (s, (coefficients, density)) in dc.into_iter().zip(dp).enumerate() {
        let fock = combine(p.fock_explicit[s], &induced[s], 1.)?;
        let projected = algebra::project(ctx, r.fock[s], r.coefficients[s], &coefficients)?;
        let moving = algebra::hermitian_sum(ctx, &projected)?;
        let mo_fock = combine(&h::congruence(ctx, &fock, r.coefficients[s])?, &moving, 1.)?;
        channels.push(Channel {
            coefficients,
            density,
            fock,
            mo_fock,
        });
    }
    channels
        .try_into()
        .map_err(|_| invalid("two spin channels required"))
}
