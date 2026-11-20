//! Native factor-space or full-integral least-squares tensor hypercontraction.
//!
//! W_l,pq ≈ sum_mu Y_mu,l X_p,mu X_q,mu, hence
//! (pq|rs) ≈ sum_mu,nu X_p,mu X_q,mu Z_mu,nu X_r,nu X_s,nu,
//! Z=Y Y^T. The default fits Cholesky factors; [`Objective::Integrals`] minimizes
//! the full four-index residual using factor-space contractions, without JAX.
//! The THC representation is
//! Eq. (4) of <https://arxiv.org/abs/2011.03494>. A measured factor residual
//! and a separate triangle/Weyl replacement bound accompany every result.
//! No global optimum, chemical accuracy, circuit cost or workflow default is implied.

use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, dual::Real, linalg::eigh, reduce, workspace::Reservation};

mod integral_objective;
mod mean_field;
pub mod rank;
pub mod transport;

/// Quantity minimized by the native local variable-projection optimizer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Objective {
    /// Half squared relative Frobenius residual of the supplied factors.
    #[default]
    Factors,
    /// Half squared relative Frobenius residual of their full ERI tensor.
    /// Equivalent minimizers to Lee et al. Eq. (6), without lambda regularization.
    Integrals,
}

/// Native local-fit controls. Initial leaves are explicit caller input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Factor residual (legacy default) or the full integral residual.
    pub objective: Objective,
    /// Accepted nonlinear steps; zero evaluates the initial linear fit only.
    pub max_iterations: usize,
    /// Relative residual target for the selected objective; not a Hartree target.
    pub residual_target: f64,
    /// Norm of the projected gradient of half the squared relative residual.
    pub gradient_tolerance: f64,
    /// Reject product Gram matrices with min/max eigenvalue at or below this.
    /// No eigenvectors are silently dropped; rank stays fixed during the fit.
    pub metric_cutoff: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            objective: Objective::Factors,
            max_iterations: 500,
            residual_target: 1e-8,
            gradient_tolerance: 1e-8,
            metric_cutoff: 1e-10,
        }
    }
}

impl Settings {
    /// Check the public control domain without allocating fit workspace.
    /// # Errors
    /// Refuses invalid iteration, residual, gradient or metric controls.
    pub fn validate(self) -> Result<Self> {
        if self.max_iterations > 10_000
            || !self.residual_target.is_finite()
            || !(0.0..1.0).contains(&self.residual_target)
            || !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance <= 0.0
            || !self.metric_cutoff.is_finite()
            || !(1e-14..=1e-2).contains(&self.metric_cutoff)
        {
            return Err(invalid(
                "requires valid bounded iteration, residual, gradient and metric controls",
            ));
        }
        Ok(self)
    }
}

/// Why local optimization ended; stationarity is not a residual certificate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The requested relative residual for the selected objective was reached.
    ResidualTarget,
    /// The projected gradient is small, possibly at a poor stationary point.
    Stationary,
    /// The accepted-step limit was reached.
    IterationLimit,
    /// No admissible decreasing step survived bounded backtracking.
    LineSearchStalled,
}

/// Retained native THC factors. Large storage stays charged until drop.
/// Implements [`qemicore_tensor::mean_field::TwoElectron`] for explicit
/// finite-basis consumers, using the fitted interaction and ignoring optional
/// orbital hints. See [`Self::mean_field_workspace_bytes`] for caller admission.
#[derive(Debug)]
pub struct Factorization<'a> {
    leaves: Matrix<f64>,
    mixing: Matrix<f64>,
    core: Matrix<f64>,
    /// Termination reason; no boolean conflates stationarity with accuracy.
    pub stop: Stop,
    /// Objective defining the loss, residual and gradient diagnostics.
    pub objective: Objective,
    /// Half squared relative objective residual after each accepted iterate.
    pub loss_history: Vec<f64>,
    /// Final relative residual of the selected objective.
    pub relative_residual: f64,
    /// Relative factor residual, also reported when optimizing the integral tensor.
    pub factor_relative_residual: f64,
    /// Final tangent-gradient norm; not an energy error estimate.
    pub gradient_norm: f64,
    /// Smallest/largest product-metric eigenvalue at the final iterate.
    pub metric_ratio: f64,
    /// Error from replacing supplied factors, with normal-ordered h and all
    /// constants fixed. Does not include prior Cholesky or floating-point enclosure.
    pub replacement_error: ErrorTerm,
    _storage: Reservation<'a>,
}

impl Factorization<'_> {
    /// Carry this retained interaction into a supplied orbital frame without refitting.
    /// Original fit diagnostics and bounds remain in their original coordinate norm.
    /// # Errors
    /// Refuses malformed/nonfinite coefficients, size overflow, exhausted memory
    /// or cancellation. See [`transport::Transformed`] for basis obligations.
    pub fn transform<'ctx, 'source>(
        &'source self,
        ctx: &'ctx Ctx,
        coefficients: &Matrix<f64>,
    ) -> Result<transport::Transformed<'ctx, 'source>> {
        transport::new(ctx, self, coefficients)
    }

    /// Unit-norm spatial leaf columns X. Their signs have no physical effect.
    #[must_use]
    pub fn leaves(&self) -> &Matrix<f64> {
        &self.leaves
    }
    /// Positive-semidefinite core Z=Y Y^T, in Hartree.
    #[must_use]
    pub fn core(&self) -> &Matrix<f64> {
        &self.core
    }
    /// Original-order factor coefficients Y, in square-root Hartree.
    #[must_use]
    pub fn mixing(&self) -> &Matrix<f64> {
        &self.mixing
    }

    /// Reconstruct one original-order factor without a four-index tensor.
    /// # Errors
    /// Refuses an invalid index, memory exhaustion, cancellation or overflow.
    pub fn reconstruct_factor(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        if index >= self.mixing.cols() {
            return Err(invalid("factor index is out of range"));
        }
        let _scratch = reserve(ctx, size(self.leaves.rows(), self.leaves.cols(), 1, 0)?)?;
        let w = synthesize(ctx, &self.leaves, self.mixing.column(index))?;
        finite(&w)?;
        Ok(w)
    }

    /// Coulomb J_pq=sum_rs (pq|rs)P_rs and exchange K_pq=sum_rs (pr|qs)P_rs.
    /// General finite densities are supported; no density physicality is inferred.
    /// # Errors
    /// Refuses shape/nonfinite inputs, memory exhaustion, cancellation or overflow.
    pub fn contract(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        contract(ctx, &self.leaves, &self.core, density)
    }
}

// Shared unchanged arithmetic for original fits and explicitly transported views.
fn contract(
    ctx: &Ctx,
    leaves: &Matrix<f64>,
    core: &Matrix<f64>,
    density: &Matrix<f64>,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    let n = leaves.rows();
    let m = leaves.cols();
    if density.rows() != n || density.cols() != n || !density.all_finite() {
        return Err(invalid(
            "density must be a finite matrix matching the spatial orbitals",
        ));
    }
    let _scratch = reserve(ctx, size(n, m, 1, 0)?)?;
    let xt = leaves.transpose();
    let projected = xt.matmul(density)?.matmul(leaves)?;
    ctx.check_cancelled()?;
    let mut weights = Matrix::zeros(m, m);
    let mut diagonal = vec![0.0; m];
    let mut terms = vec![0.0; m];
    for (mu, value) in diagonal.iter_mut().enumerate() {
        ctx.check_cancelled()?;
        for (nu, term) in terms.iter_mut().enumerate() {
            weights.set(mu, nu, core.get(mu, nu) * projected.get(mu, nu));
            *term = core.get(mu, nu) * projected.get(nu, nu);
        }
        *value = reduce::sum(&terms);
    }
    let j = synthesize(ctx, leaves, &diagonal)?;
    let k = leaves.matmul(&weights)?.matmul(&xt)?;
    finite(&j)?;
    finite(&k)?;
    Ok((j, k))
}

/// Deterministic starting columns: a dense Householder-rotated coordinate basis,
/// then normalized sums of distinct columns. At full pair rank these span all
/// symmetric matrices. This is a starting guess, not an optimized rank selection.
/// Returned storage is caller-owned; allocation is checked before construction.
/// # Errors
/// Refuses zero/excess rank, size overflow, exhausted memory and cancellation.
pub fn pair_leaves(ctx: &Ctx, orbitals: usize, rank: usize) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    dimensions(orbitals, rank)?;
    let _scratch = reserve(ctx, size(orbitals, rank, 1, 0)?)?;
    let mut reflection = Matrix::identity(orbitals);
    let mut v = vec![1.0; orbitals];
    // Distinct bounded components without integer-to-float precision loss.
    for (i, x) in v.iter_mut().enumerate() {
        *x += if i % 2 == 0 { 0.25 } else { -0.25 };
    }
    let norm = reduce::dot(&v, &v);
    for p in 0..orbitals {
        ctx.check_cancelled()?;
        for q in 0..orbitals {
            reflection.set(p, q, reflection.get(p, q) - 2.0 * v[p] * v[q] / norm);
        }
    }
    let mut x = Matrix::zeros(orbitals, rank);
    let mut col = 0;
    for a in 0..orbitals {
        if col == rank {
            break;
        }
        for p in 0..orbitals {
            x.set(p, col, reflection.get(p, a));
        }
        col += 1;
    }
    for a in 0..orbitals {
        for b in a + 1..orbitals {
            ctx.check_cancelled()?;
            if col == rank {
                return Ok(x);
            }
            for p in 0..orbitals {
                x.set(
                    p,
                    col,
                    (reflection.get(p, a) + reflection.get(p, b)) * std::f64::consts::FRAC_1_SQRT_2,
                );
            }
            col += 1;
        }
    }
    Ok(x)
}

/// Fit shared orbital products to supplied real symmetric Cholesky factors.
/// Linear coefficients are refitted at every trial; normalized leaf columns
/// move by tangent-gradient descent with Armijo backtracking. All rank decisions
/// are explicit: an ill-conditioned initial metric is refused, an ill-conditioned
/// trial is backtracked, and a stopped fit retains its actual residual and bound.
///
/// The default objective is 1/2 sum_l ||W_l-X diag(Y_l) X^T||_F² / sum_l ||W_l||_F².
/// The integral objective is 1/2 ||V-Vfit||_F² / ||V||_F² with V=sum_l W_l W_l^T
/// in ordered-pair coordinates. Fixed-leaf optimal Z is still Y Y^T, with Y
/// obtained from the same linear refit. Neither objective includes lambda penalties.
/// No four-index array or external optimizer is used. New product/residual
/// kernels share Real arithmetic; the metric eigensolve is value-only.
///
/// # Errors
/// Refuses malformed/nonfinite factors/leaves/settings, an ill-conditioned initial
/// metric, count/arithmetic overflow, exhausted memory and cancellation.
pub fn fit_thc<'a>(
    ctx: &'a Ctx,
    vectors: &[Matrix<f64>],
    initial: &Matrix<f64>,
    settings: Settings,
) -> Result<Factorization<'a>> {
    ctx.check_cancelled()?;
    let (n, m, l) = (initial.rows(), initial.cols(), vectors.len());
    dimensions(n, m)?;
    let scale = validate(ctx, vectors, initial, settings)?;
    let base = size(n, m, l, settings.max_iterations)?;
    let bytes = fit_workspace_bytes(n, m, l, settings)?;
    // Reserve output separately so temporary workspace releases on return.
    let output = base / 4;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, output)?;
    let _scratch = Reservation::new(ctx, bytes - output)?;
    let norm = match settings.objective {
        Objective::Factors => target_norm(ctx, vectors, scale)?,
        Objective::Integrals => integral_objective::target_norm(ctx, vectors, scale)?,
    };
    let mut x = initial.clone();
    normalize(ctx, &mut x)?;
    let mut state = evaluate_objective(ctx, vectors, &x, scale, norm, settings)?
        .ok_or_else(|| invalid("initial orbital-product metric is ill-conditioned"))?;
    let mut history = vec![state.loss];
    let mut step: f64 = 1.0;
    let stop = loop {
        if (2.0 * state.loss).sqrt() <= settings.residual_target {
            break Stop::ResidualTarget;
        }
        let g2 = reduce::dot(state.gradient.as_slice(), state.gradient.as_slice());
        if !g2.is_finite() {
            return Err(numeric());
        }
        if g2.sqrt() <= settings.gradient_tolerance {
            break Stop::Stationary;
        }
        if history.len() > settings.max_iterations {
            break Stop::IterationLimit;
        }
        let mut accepted = None;
        for _ in 0..30 {
            ctx.check_cancelled()?;
            let mut trial = x.axpy(-step, &state.gradient)?;
            normalize(ctx, &mut trial)?;
            if let Some(next) = evaluate_objective(ctx, vectors, &trial, scale, norm, settings)?
                && next.loss <= state.loss - 1e-4 * step * g2
            {
                accepted = Some((trial, next));
                break;
            }
            step *= 0.5;
        }
        let Some((next_x, next)) = accepted else {
            break Stop::LineSearchStalled;
        };
        x = next_x;
        state = next;
        history.push(state.loss);
        ctx.progress(None, Some(state.loss), None);
        step = (step * 1.5).min(100.0);
    };
    let gradient_norm = reduce::dot(state.gradient.as_slice(), state.gradient.as_slice()).sqrt();
    let factor_relative_residual = match settings.objective {
        Objective::Factors => (2.0 * state.loss).sqrt(),
        Objective::Integrals => {
            let factor_norm = target_norm(ctx, vectors, scale)?;
            (2.0 * loss_gradient(ctx, vectors, &x, &state.mixing, scale, factor_norm)?.0).sqrt()
        }
    };
    for col in 0..state.mixing.cols() {
        ctx.check_cancelled()?;
        for row in 0..state.mixing.rows() {
            state
                .mixing
                .set(row, col, state.mixing.get(row, col) * scale);
        }
    }
    finite(&state.mixing)?;
    let core = state.mixing.matmul(&state.mixing.transpose())?;
    finite(&core)?;
    let replacement_error = replacement(ctx, vectors, &x, &state.mixing)?;
    Ok(Factorization {
        leaves: x,
        mixing: state.mixing,
        core,
        stop,
        objective: settings.objective,
        factor_relative_residual,
        relative_residual: (2.0 * state.loss).sqrt(),
        gradient_norm,
        metric_ratio: state.metric_ratio,
        loss_history: history,
        replacement_error,
        _storage: storage,
    })
}

/// Conservative additional fit workspace, excluding caller-owned factors/leaves.
/// Includes retained output and scratch for both the current and trial iterates.
///
/// # Errors
/// Refuses invalid dimensions/settings, zero factor count or size overflow.
pub fn fit_workspace_bytes(
    n: usize,
    rank: usize,
    factors: usize,
    settings: Settings,
) -> Result<u64> {
    dimensions(n, rank)?;
    settings.validate()?;
    if factors == 0 {
        return Err(invalid("at least one input factor is required"));
    }
    let base = size(n, rank, factors, settings.max_iterations)?;
    let extra = match settings.objective {
        Objective::Factors => 0,
        Objective::Integrals => integral_objective::workspace_bytes(n, factors)?,
    };
    base.checked_add(extra).ok_or_else(numeric)
}

struct State {
    mixing: Matrix<f64>,
    gradient: Matrix<f64>,
    loss: f64,
    metric_ratio: f64,
}

#[cfg(test)]
fn evaluate(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    x: &Matrix<f64>,
    scale: f64,
    norm: f64,
    cutoff: f64,
) -> Result<Option<State>> {
    evaluate_objective(
        ctx,
        vectors,
        x,
        scale,
        norm,
        Settings {
            metric_cutoff: cutoff,
            ..Settings::default()
        },
    )
}

fn evaluate_objective(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    x: &Matrix<f64>,
    scale: f64,
    norm: f64,
    settings: Settings,
) -> Result<Option<State>> {
    let cutoff = settings.metric_cutoff;
    let m = x.cols();
    let gram = product_gram(ctx, x)?;
    let (e, u) = eigh(ctx, &gram)?;
    let ratio = e[0] / e[m - 1];
    if ratio <= cutoff {
        return Ok(None);
    }
    let mut mixing = Matrix::zeros(m, vectors.len());
    let mut rhs = vec![0.0; m];
    let mut weights = vec![0.0; m];
    let mut terms = vec![0.0; m];
    for (l, w) in vectors.iter().enumerate() {
        ctx.check_cancelled()?;
        for (mu, b) in rhs.iter_mut().enumerate() {
            *b = quadratic(ctx, w, x.column(mu), scale)?;
        }
        for a in 0..m {
            weights[a] = reduce::dot(u.column(a), &rhs) / e[a];
        }
        for mu in 0..m {
            for a in 0..m {
                terms[a] = u.get(mu, a) * weights[a];
            }
            mixing.set(mu, l, reduce::sum(&terms));
        }
    }
    finite(&mixing)?;
    let (loss, mut gradient) = match settings.objective {
        Objective::Factors => loss_gradient(ctx, vectors, x, &mixing, scale, norm)?,
        Objective::Integrals => {
            integral_objective::loss_gradient(ctx, vectors, x, &mixing, scale, norm)?
        }
    };
    for mu in 0..m {
        let radial = reduce::dot(x.column(mu), gradient.column(mu));
        for p in 0..x.rows() {
            gradient.set(p, mu, gradient.get(p, mu) - radial * x.get(p, mu));
        }
    }
    finite(&gradient)?;
    if !loss.is_finite() || loss < 0.0 {
        return Err(numeric());
    }
    Ok(Some(State {
        mixing,
        gradient,
        loss,
        metric_ratio: ratio,
    }))
}

fn product_gram<R: Real>(ctx: &Ctx, x: &Matrix<R>) -> Result<Matrix<R>> {
    let mut gram = Matrix::zeros(x.cols(), x.cols());
    for mu in 0..x.cols() {
        ctx.check_cancelled()?;
        for nu in 0..=mu {
            let s = reduce::dot_real(x.column(mu), x.column(nu));
            gram.set(mu, nu, s * s);
            gram.set(nu, mu, s * s);
        }
    }
    Ok(gram)
}

fn quadratic<R: Real>(ctx: &Ctx, w: &Matrix<f64>, x: &[R], scale: f64) -> Result<R> {
    let mut rows = vec![R::ZERO; x.len()];
    let mut terms = vec![R::ZERO; x.len()];
    for p in 0..x.len() {
        ctx.check_cancelled()?;
        for q in 0..x.len() {
            terms[q] = R::from_f64(w.get(p, q) / scale) * x[q];
        }
        rows[p] = x[p] * reduce::sum_real(&terms);
    }
    Ok(reduce::sum_real(&rows))
}

fn synthesize<R: Real>(ctx: &Ctx, x: &Matrix<R>, y: &[R]) -> Result<Matrix<R>> {
    let mut w = Matrix::zeros(x.rows(), x.rows());
    let mut terms = vec![R::ZERO; x.cols()];
    for p in 0..x.rows() {
        ctx.check_cancelled()?;
        for q in 0..=p {
            for mu in 0..x.cols() {
                terms[mu] = x.get(p, mu) * x.get(q, mu) * y[mu];
            }
            let v = reduce::sum_real(&terms);
            w.set(p, q, v);
            w.set(q, p, v);
        }
    }
    Ok(w)
}

// Variable projection: the linear coefficients satisfy the normal equations,
// so their derivative drops out. The fixed-coefficient kernel is scalar-generic.
fn loss_gradient<R: Real>(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    x: &Matrix<R>,
    y: &Matrix<R>,
    scale: f64,
    norm: f64,
) -> Result<(R, Matrix<R>)> {
    let (n, m) = (x.rows(), x.cols());
    let denominator = if norm == 0.0 { 1.0 } else { norm };
    let mut gradient = Matrix::zeros(n, m);
    let mut losses = Vec::with_capacity(vectors.len());
    let mut terms = vec![R::ZERO; n];
    for (l, w) in vectors.iter().enumerate() {
        let mut residual = synthesize(ctx, x, y.column(l))?;
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in 0..n {
                residual.set(p, q, R::from_f64(w.get(p, q) / scale) - residual.get(p, q));
            }
        }
        losses.push(
            reduce::dot_real(residual.as_slice(), residual.as_slice())
                * R::from_f64(0.5 / denominator),
        );
        for mu in 0..m {
            ctx.check_cancelled()?;
            for p in 0..n {
                for (q, term) in terms.iter_mut().enumerate() {
                    *term = (residual.get(p, q) + residual.get(q, p)) * x.get(q, mu);
                }
                gradient.set(
                    p,
                    mu,
                    gradient.get(p, mu)
                        - R::from_f64(1.0 / denominator) * y.get(mu, l) * reduce::sum_real(&terms),
                );
            }
        }
    }
    Ok((reduce::sum_real(&losses), gradient))
}

fn replacement(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    x: &Matrix<f64>,
    mixing: &Matrix<f64>,
) -> Result<ErrorTerm> {
    let mut bounds = Vec::with_capacity(vectors.len());
    for (l, w) in vectors.iter().enumerate() {
        let fitted = synthesize(ctx, x, mixing.column(l))?;
        let differences: Vec<f64> = w
            .as_slice()
            .iter()
            .zip(fitted.as_slice())
            .map(|(a, b)| (a - b).abs())
            .collect();
        let original: Vec<f64> = w.as_slice().iter().map(|v| v.abs()).collect();
        let retained: Vec<f64> = fitted.as_slice().iter().map(|v| v.abs()).collect();
        bounds.push(
            2.0 * reduce::sum(&differences) * (reduce::sum(&original) + reduce::sum(&retained)),
        );
    }
    let bound = reduce::sum(&bounds);
    if !bound.is_finite() {
        return Err(numeric());
    }
    let mut term = ErrorTerm::symmetric(TermKind::Factorization, bound, ConfidenceBasis::Bound);
    term.source=Some("THC factor replacement: 2 sum_l ||W_l-Wfit_l||_1 (||W_l||_1+||Wfit_l||_1), triangle/Weyl bound at fixed normal-ordered h and nuclear/core constants; excludes prior Cholesky, basis/active-space and finite-register errors; ordinary f64 is not an outward-rounded enclosure".into());
    Ok(term)
}

fn normalize<R: Real>(ctx: &Ctx, x: &mut Matrix<R>) -> Result<()> {
    let mut scaled = vec![R::ZERO; x.rows()];
    for mu in 0..x.cols() {
        ctx.check_cancelled()?;
        let scale = x
            .column(mu)
            .iter()
            .fold(0.0_f64, |a, b| a.max(b.value().abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(invalid("leaf columns must have finite nonzero norms"));
        }
        for (p, s) in scaled.iter_mut().enumerate() {
            *s = x.get(p, mu) / R::from_f64(scale);
        }
        let norm = reduce::dot_real(&scaled, &scaled).sqrt();
        for (p, value) in scaled.iter().enumerate() {
            x.set(p, mu, *value / norm);
        }
    }
    Ok(())
}

fn target_norm(ctx: &Ctx, vectors: &[Matrix<f64>], scale: f64) -> Result<f64> {
    let mut sum = 0.0;
    for w in vectors {
        ctx.check_cancelled()?;
        let values: Vec<f64> = w.as_slice().iter().map(|v| v / scale).collect();
        sum += reduce::dot(&values, &values);
    }
    if !sum.is_finite() {
        return Err(numeric());
    }
    Ok(sum)
}

fn dimensions(n: usize, m: usize) -> Result<()> {
    let max = n
        .checked_add(1)
        .and_then(|v| n.checked_mul(v))
        .map(|v| v / 2)
        .ok_or_else(numeric)?;
    if n == 0 || m == 0 || m > max {
        return Err(invalid(
            "requires positive dimension and rank at most n(n+1)/2",
        ));
    }
    Ok(())
}

fn validate(ctx: &Ctx, vectors: &[Matrix<f64>], initial: &Matrix<f64>, s: Settings) -> Result<f64> {
    let n = initial.rows();
    s.validate()?;
    if vectors.is_empty() || !initial.all_finite() {
        return Err(invalid(
            "requires finite matching symmetric factors/leaves and valid bounded fit controls",
        ));
    }
    let mut scale = 0.0_f64;
    for w in vectors {
        ctx.check_cancelled()?;
        if w.rows() != n || w.cols() != n || !w.all_finite() {
            return Err(invalid(
                "factors must be finite symmetric matrices matching the leaves",
            ));
        }
        let magnitude = w.as_slice().iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        if magnitude > 0.0 {
            for p in 0..n {
                ctx.check_cancelled()?;
                for q in 0..p {
                    if (w.get(p, q) / magnitude - w.get(q, p) / magnitude).abs() > 1e-12 {
                        return Err(invalid("factors must be symmetric relative to their scale"));
                    }
                }
            }
        }
        scale = scale.max(magnitude);
    }
    Ok(scale.max(f64::MIN_POSITIVE))
}

fn size(n: usize, m: usize, l: usize, iterations: usize) -> Result<u64> {
    let mut count = 0usize;
    for (a, b, k) in [
        (n, n, 12usize),
        (m, m, 32),
        (n, m, 24),
        (m, l, 16),
        (l, 1, 16),
        (iterations + 1, 1, 8),
    ] {
        count = count
            .checked_add(
                a.checked_mul(b)
                    .and_then(|v| v.checked_mul(k))
                    .ok_or_else(numeric)?,
            )
            .ok_or_else(numeric)?;
    }
    let bytes = count
        .checked_mul(8)
        .filter(|v| isize::try_from(*v).is_ok())
        .ok_or_else(numeric)?;
    u64::try_from(bytes).map_err(|_| numeric())
}
fn reserve(ctx: &Ctx, bytes: u64) -> Result<Reservation<'_>> {
    ctx.check_cancelled()?;
    ctx.memory().check(bytes)?;
    Reservation::new(ctx, bytes)
}
fn finite(x: &Matrix<f64>) -> Result<()> {
    if x.all_finite() {
        Ok(())
    } else {
        Err(numeric())
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thc".into(),
        message: message.into(),
    }
}
fn numeric() -> QError {
    QError::Numeric {
        operation: "native THC".into(),
        message: "nonfinite arithmetic or size overflow".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::dual::Dual;

    #[test]
    fn scalar_generic_residual_gradient_matches_duals_and_variable_projection() {
        let ctx = Ctx::new();
        let w = vec![Matrix::from_col_major(2, 2, vec![0.7, 0.2, 0.2 + 1e-13, -0.3]).unwrap()];
        let mut x = Matrix::from_col_major(2, 2, vec![0.8, 0.3, -0.2, 0.7]).unwrap();
        normalize(&ctx, &mut x).unwrap();
        let y = Matrix::from_col_major(2, 1, vec![0.4, -0.5]).unwrap();
        let norm = target_norm(&ctx, &w, 1.0).unwrap();
        let (value, g) = loss_gradient(&ctx, &w, &x, &y, 1.0, norm).unwrap();
        for index in 0..4 {
            let xd = Matrix::from_col_major(
                2,
                2,
                x.as_slice()
                    .iter()
                    .enumerate()
                    .map(|(i, v)| Dual {
                        value: *v,
                        derivative: f64::from(i == index),
                    })
                    .collect(),
            )
            .unwrap();
            let yd = Matrix::from_col_major(
                2,
                1,
                y.as_slice().iter().map(|v| Dual::constant(*v)).collect(),
            )
            .unwrap();
            let (dual, _) = loss_gradient(&ctx, &w, &xd, &yd, 1.0, norm).unwrap();
            assert_eq!(value.to_bits(), dual.value.to_bits());
            assert!((dual.derivative - g.as_slice()[index]).abs() < 1e-12);
        }
        let state = evaluate(&ctx, &w, &x, 1.0, norm, 1e-10).unwrap().unwrap();
        for p in 0..2 {
            for mu in 0..2 {
                let shifted = |step| {
                    let mut trial = x.clone();
                    trial.set(p, mu, trial.get(p, mu) + step);
                    normalize(&ctx, &mut trial).unwrap();
                    evaluate(&ctx, &w, &trial, 1.0, norm, 1e-10)
                        .unwrap()
                        .unwrap()
                        .loss
                };
                let numeric = (shifted(1e-5) - shifted(-1e-5)) / 2e-5;
                assert!((numeric - state.gradient.get(p, mu)).abs() < 1e-7);
            }
        }
    }
}
