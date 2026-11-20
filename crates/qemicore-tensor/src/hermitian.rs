//! Native complex linear algebra with explicit conjugation and fixed ordering.
//! Input Hermiticity is exact; no triangle is silently selected from bad input.
//! Returned matrices use admission-only accounting. Simultaneously retained
//! inputs/outputs are caller-funded; eigensolver scratch is reserved until return.
//!
//! Validation, products, adjoints and congruences are generic over the
//! component scalar. They are field operations in a fixed order, so the `f64`
//! instance is bit for bit what it was and a dual instance carries its
//! derivative through the same arithmetic, with no derivative-order ceiling.
//! Finiteness and exact Hermiticity are required of every scalar channel, not
//! of the values alone: a derivative that is not Hermitian would otherwise
//! give a plausible, wrong tangent.
//!
//! The eigensolver is not ported. [`eigh`] takes `f64` components, and
//! [`eigh_scalar`] refuses a scalar that carries a derivative by
//! [`EIGH_CERTIFICATE`] rather than solving for its values and dropping the rest.
//! It has a quote of its own, [`eigh_scalar_workspace_bytes`], which is larger
//! than [`eigh_workspace_bytes`] at every nonzero dimension.
use crate::{
    basis::SampleScalar,
    complex::{Complex as C, ComplexOf},
    dense::Matrix,
    dual::{Certificate, Real},
    reduce,
    scalar::Scalar,
    workspace::Reservation,
};
use qemicore_common::{QError, Result, ctx::Ctx};

const TOLERANCE: f64 = 16. * f64::EPSILON;
const MAX_SWEEPS: usize = 100;

/// Derivative orders [`eigh`] is certified to: none.
///
/// The Jacobi sweeps choose each rotation from values, stop on the value of
/// the largest off-diagonal element, and fix order and phase by conventions on
/// values. No eigenvalue or eigenvector derivative of this kernel has been
/// derived or tested, and in a degenerate subspace the eigenvectors have none.
/// The ceiling is therefore zero, and [`eigh_scalar`] refuses everything above.
pub const EIGH_CERTIFICATE: Certificate = Certificate::new("qemicore_tensor::hermitian::eigh", &[]);

/// Validate a finite square exactly Hermitian matrix, including real diagonals.
/// Empty matrices are allowed by this algebra layer.
///
/// Every scalar channel is held to both conditions: a derivative channel must
/// itself be finite and exactly Hermitian, as the derivative of a Hermitian
/// path is.
///
/// # Errors
/// Refuses malformed input and cancellation without modifying the matrix.
pub fn validate<R: Real + SampleScalar>(ctx: &Ctx, a: &Matrix<ComplexOf<R>>) -> Result<()> {
    ctx.check_cancelled()?;
    if a.rows() != a.cols() {
        return Err(invalid("square Hermitian matrix required"));
    }
    finite(ctx, a)?;
    for i in 0..a.rows() {
        ctx.check_cancelled()?;
        for j in 0..=i {
            if a.get(i, j) != a.get(j, i).conj() {
                return Err(invalid("matrix must be exactly Hermitian"));
            }
        }
    }
    Ok(())
}

/// Checked storage for three complex matrices, eigenvalues/order and overhead.
/// Input storage is excluded; the reservation releases when `eigh` returns.
///
/// # Errors
/// Refuses byte/address-space overflow.
pub fn eigh_workspace_bytes(n: usize) -> Result<u64> {
    bytes::<f64>(n, n)?
        .checked_mul(3)
        .and_then(|v| v.checked_add((n as u64).checked_mul(32)?))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .map(|v| v.max(1 << 20))
        .ok_or_else(|| invalid("Hermitian eigensolver size overflow"))
}

/// Checked storage for [`eigh_scalar`]: [`eigh_workspace_bytes`] and two more
/// complex-`f64` matrices, the value copy and the unlifted eigenvectors.
/// Input storage is excluded; the reservation releases when `eigh_scalar`
/// returns. It is one reservation of at least the accounting threshold, so it
/// is charged at every dimension and [`eigh`]'s own quote does not admit this
/// call for any nonempty matrix.
///
/// # Errors
/// Refuses byte/address-space overflow.
pub fn eigh_scalar_workspace_bytes(n: usize) -> Result<u64> {
    let solver = eigh_workspace_bytes(n)?;
    bytes::<f64>(n, n)?
        .checked_mul(2)
        .and_then(|copies| copies.checked_add(solver))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("Hermitian eigensolver size overflow"))
}

/// Ascending eigenvalues of a Hermitian matrix, without eigenvectors:
/// unblocked Householder reduction to a Hermitian tridiagonal (each reflector
/// `I − τvv†` chosen so the reduced column is a real multiple of the first
/// unit vector, so the off-diagonal is real), then the implicit-shift QL of
/// the real solver on it. About half the work of the real `2n × 2n`
/// embedding and a small fraction of [`eigh`]'s Jacobi sweeps; values agree
/// with [`eigh`]'s to rounding, not to the bit.
///
/// # Errors
/// Refuses non-Hermitian/nonfinite input, a QL iteration that does not
/// converge, and cancellation.
#[allow(
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    reason = "index arithmetic of a dense reduction"
)]
pub fn eigvalsh(ctx: &Ctx, a: &Matrix<C>) -> Result<Vec<f64>> {
    validate(ctx, a)?;
    let n = a.rows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut h: Vec<C> = a.as_slice().to_vec();
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    let mut v = vec![C::ZERO; n];
    let mut p = vec![C::ZERO; n];
    for k in 0..n.saturating_sub(1) {
        if k % 16 == 0 {
            ctx.check_cancelled()?;
        }
        let m = n - k - 1;
        let mut norm2 = 0.0;
        for i in k + 1..n {
            norm2 += h[i * n + k].norm_sqr();
        }
        let x0 = h[(k + 1) * n + k];
        let tail = norm2 - x0.norm_sqr();
        if tail <= f64::MIN_POSITIVE {
            // Already tridiagonal in this column; the phase of x0 is removable.
            e[k] = x0.norm_sqr().sqrt();
            continue;
        }
        let xnorm = norm2.sqrt();
        let size = x0.norm_sqr().sqrt();
        let phase = if size > 0.0 {
            x0.scale(1.0 / size)
        } else {
            C::ONE
        };
        let alpha = phase.scale(-xnorm);
        for (j, i) in (k + 1..n).enumerate() {
            v[j] = h[i * n + k];
        }
        v[0] = v[0] - alpha;
        let vnorm2: f64 = v[..m].iter().map(|z| z.norm_sqr()).sum();
        let tau = 2.0 / vnorm2;
        // p = τ B v, B the trailing block.
        for (r, i) in (k + 1..n).enumerate() {
            let mut sum = C::ZERO;
            for (c, j) in (k + 1..n).enumerate() {
                sum += h[i * n + j] * v[c];
            }
            p[r] = sum.scale(tau);
        }
        let mut vp = 0.0;
        for r in 0..m {
            vp += (v[r].conj() * p[r]).re;
        }
        let half = 0.5 * tau * vp;
        for r in 0..m {
            p[r] = p[r] - v[r].scale(half);
        }
        // B ← B − v w† − w v†, w = p − ½τ(v†p) v.
        for (r, i) in (k + 1..n).enumerate() {
            for (c, j) in (k + 1..n).enumerate() {
                h[i * n + j] = h[i * n + j] - (v[r] * p[c].conj() + p[r] * v[c].conj());
            }
        }
        e[k] = xnorm;
    }
    for i in 0..n {
        d[i] = h[i * n + i].re;
    }
    crate::linalg::ql_values(ctx, d, e)
}

/// Ascending Hermitian eigenpairs, with eigenvectors in columns.
/// Fixed-order cyclic unitary Jacobi rotations act on a scaled matrix. Phases
/// make the first largest-magnitude component real-positive. Ties use original
/// column order; no unique basis or continuity in degenerate spaces is promised.
/// The real eigensolver and its arithmetic are unchanged.
///
/// # Errors
/// Refuses non-Hermitian/nonfinite input, memory exhaustion, cancellation,
/// unrepresentable eigenvalues or failure to converge in 100 sweeps.
pub fn eigh(ctx: &Ctx, a: &Matrix<C>) -> Result<(Vec<f64>, Matrix<C>)> {
    validate(ctx, a)?;
    let _memory = Reservation::new(ctx, eigh_workspace_bytes(a.rows())?)?;
    jacobi(ctx, a)
}

/// The sweeps of [`eigh`], for a matrix already validated and a workspace
/// already reserved by the caller.
fn jacobi(ctx: &Ctx, a: &Matrix<C>) -> Result<(Vec<f64>, Matrix<C>)> {
    let n = a.rows();
    let scale = a
        .as_slice()
        .iter()
        .fold(0_f64, |s, z| s.max(z.re.abs()).max(z.im.abs()));
    let mut m = a.clone();
    if scale > 0. {
        for j in 0..n {
            for i in 0..n {
                let z = m.get(i, j);
                m.set(i, j, C::new(z.re / scale, z.im / scale));
            }
        }
    }
    let mut v = Matrix::identity(n);
    for _ in 0..MAX_SWEEPS {
        ctx.check_cancelled()?;
        let mut off = 0_f64;
        for p in 0..n {
            for q in p + 1..n {
                off = off.max(magnitude(m.get(p, q)));
            }
        }
        if off <= TOLERANCE {
            return finish(ctx, &m, &v, scale);
        }
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in p + 1..n {
                let z = m.get(p, q);
                let r = magnitude(z);
                if r <= TOLERANCE {
                    continue;
                }
                let u = C::new(z.re / r, z.im / r);
                let delta = m.get(q, q).re - m.get(p, p).re;
                let t = (2. * r) / (delta.abs() + delta.hypot(2. * r));
                let t = if delta < 0. { -t } else { t };
                let c = 1. / 1_f64.hypot(t);
                let s = t * c;
                rotate(ctx, &mut m, &mut v, [p, q], u, [c, s], t * r)?;
            }
        }
    }
    Err(numeric("Hermitian Jacobi did not converge in 100 sweeps"))
}

/// [`eigh`] for a caller written over the component scalar.
///
/// A scalar of derivative order zero is its value, so the solver runs on the
/// values and the result is lifted back: at `f64`, once admitted, this returns
/// the bits [`eigh`] returns. A scalar that carries a derivative is refused, by
/// [`EIGH_CERTIFICATE`], before the matrix is inspected. Solving for the values
/// would hand back eigenpairs whose derivative channels are zero, which is a
/// wrong derivative and not a missing one.
///
/// This is not admitted by [`eigh`]'s quote. It reserves
/// [`eigh_scalar_workspace_bytes`] until return, which adds the value copy and
/// the unlifted eigenvectors to the solver's workspace, so a budget of exactly
/// [`eigh_workspace_bytes`] that admits [`eigh`] refuses this call for every
/// nonempty matrix. The lifted eigenvectors are admission-checked before the
/// reservation, like every returned matrix here.
///
/// # Errors
/// Returns [`QError::Unsupported`] if `R` carries a derivative, and otherwise
/// refuses whatever [`eigh`] refuses, with memory exhaustion measured against
/// the larger quote.
pub fn eigh_scalar<R: Real + SampleScalar>(
    ctx: &Ctx,
    a: &Matrix<ComplexOf<R>>,
) -> Result<(Vec<R>, Matrix<ComplexOf<R>>)> {
    EIGH_CERTIFICATE.admit::<R>()?;
    validate(ctx, a)?;
    let n = a.rows();
    ctx.memory().check(bytes::<R>(n, n)?)?;
    let _memory = Reservation::new(ctx, eigh_scalar_workspace_bytes(n)?)?;
    // Validated above in every channel, and at order zero the value is the
    // only one.
    let plain = Matrix::from_col_major(n, n, a.as_slice().iter().map(|z| z.value()).collect())?;
    let (values, vectors) = jacobi(ctx, &plain)?;
    let lifted = vectors
        .as_slice()
        .iter()
        .map(|&z| ComplexOf::from_value(z))
        .collect();
    Ok((
        values.into_iter().map(R::from_f64).collect(),
        Matrix::from_col_major(n, n, lifted)?,
    ))
}

fn rotate(
    ctx: &Ctx,
    m: &mut Matrix<C>,
    v: &mut Matrix<C>,
    [p, q]: [usize; 2],
    u: C,
    [c, s]: [f64; 2],
    shift: f64,
) -> Result<()> {
    for k in 0..m.rows() {
        if k.is_multiple_of(256) {
            ctx.check_cancelled()?;
        }
        if k != p && k != q {
            let a = m.get(k, p);
            let b = m.get(k, q);
            let x = a.scale(c) - (u.conj() * b).scale(s);
            let y = (u * a).scale(s) + b.scale(c);
            m.set(k, p, x);
            m.set(p, k, x.conj());
            m.set(k, q, y);
            m.set(q, k, y.conj());
        }
        let a = v.get(k, p);
        let b = v.get(k, q);
        v.set(k, p, a.scale(c) - (u.conj() * b).scale(s));
        v.set(k, q, (u * a).scale(s) + b.scale(c));
    }
    m.set(p, p, C::real(m.get(p, p).re - shift));
    m.set(q, q, C::real(m.get(q, q).re + shift));
    m.set(p, q, C::ZERO);
    m.set(q, p, C::ZERO);
    Ok(())
}

fn finish(ctx: &Ctx, m: &Matrix<C>, v: &Matrix<C>, scale: f64) -> Result<(Vec<f64>, Matrix<C>)> {
    let n = m.rows();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| m.get(i, i).re.total_cmp(&m.get(j, j).re).then(i.cmp(&j)));
    let values: Vec<_> = order.iter().map(|&i| m.get(i, i).re * scale).collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err(numeric("unrepresentable Hermitian eigenvalue"));
    }
    let mut out = Matrix::zeros(n, n);
    for (j, &old) in order.iter().enumerate() {
        ctx.check_cancelled()?;
        let mut pivot = 0;
        for i in 1..n {
            if magnitude(v.get(i, old)) > magnitude(v.get(pivot, old)) {
                pivot = i;
            }
        }
        let z = v.get(pivot, old);
        let r = magnitude(z);
        let phase = C::new(z.re / r, -z.im / r);
        for i in 0..n {
            out.set(i, j, v.get(i, old) * phase);
        }
        out.set(pivot, j, C::real(r));
    }
    finite(ctx, &out)?;
    Ok((values, out))
}

/// Complex matrix product, with serial index-ordered inner products.
///
/// Each inner product is one left fold in index order at every length, not the
/// tiled reduction: that is the order the `f64` results were recorded in, and
/// the derivative channels of a dual scalar ride the same fold.
///
/// # Errors
/// Refuses invalid shapes, nonfinite input/output in any scalar channel,
/// overflow, memory or cancellation.
pub fn matmul<R: Real + SampleScalar>(
    ctx: &Ctx,
    a: &Matrix<ComplexOf<R>>,
    b: &Matrix<ComplexOf<R>>,
) -> Result<Matrix<ComplexOf<R>>> {
    finite(ctx, a)?;
    finite(ctx, b)?;
    if a.cols() != b.rows() {
        return Err(invalid("complex matrix product shape mismatch"));
    }
    ctx.memory().check(bytes::<R>(a.rows(), b.cols())?)?;
    let mut out = Matrix::zeros(a.rows(), b.cols());
    for j in 0..b.cols() {
        ctx.check_cancelled()?;
        for i in 0..a.rows() {
            let value = reduce::try_sum_in_order(
                ComplexOf::ZERO,
                (0..a.cols()).map(|k| Ok::<_, QError>(a.get(i, k) * b.get(k, j))),
            )?;
            out.set(i, j, value);
        }
    }
    finite(ctx, &out)?;
    Ok(out)
}

/// Conjugate transpose, never a plain transpose of complex entries.
/// The imaginary part is negated in every scalar channel.
///
/// # Errors
/// Refuses nonfinite input, overflow, insufficient memory or cancellation.
pub fn adjoint<R: Real + SampleScalar>(
    ctx: &Ctx,
    a: &Matrix<ComplexOf<R>>,
) -> Result<Matrix<ComplexOf<R>>> {
    finite(ctx, a)?;
    ctx.memory().check(bytes::<R>(a.rows(), a.cols())?)?;
    let mut out = Matrix::zeros(a.cols(), a.rows());
    for j in 0..a.cols() {
        ctx.check_cancelled()?;
        for i in 0..a.rows() {
            out.set(j, i, a.get(i, j).conj());
        }
    }
    ctx.check_cancelled()?;
    Ok(out)
}

/// Hermitian congruence `X† A X`, assembled in one triangle and conjugated.
/// A must pass exact Hermiticity validation before any imaginary diagonal
/// roundoff from the computed bilinear form is discarded.
///
/// With a dual scalar the derivatives of both `A` and `X` are carried. The
/// diagonal's imaginary part is discarded in every channel, which is roundoff
/// there too only because `A` was validated Hermitian in every channel.
///
/// # Errors
/// Refuses invalid/nonfinite input, memory/size overflow and cancellation.
pub fn congruence<R: Real + SampleScalar>(
    ctx: &Ctx,
    a: &Matrix<ComplexOf<R>>,
    x: &Matrix<ComplexOf<R>>,
) -> Result<Matrix<ComplexOf<R>>> {
    validate(ctx, a)?;
    finite(ctx, x)?;
    if a.rows() != x.rows() {
        return Err(invalid("Hermitian congruence shape mismatch"));
    }
    let peak = bytes::<R>(a.rows(), x.cols())?
        .checked_add(bytes::<R>(x.cols(), x.cols())?)
        .ok_or_else(|| invalid("congruence size overflow"))?;
    ctx.memory().check(peak)?;
    let ax = matmul(ctx, a, x)?;
    let mut out = Matrix::zeros(x.cols(), x.cols());
    for j in 0..x.cols() {
        ctx.check_cancelled()?;
        for i in 0..=j {
            let value = reduce::try_sum_in_order(
                ComplexOf::ZERO,
                (0..x.rows()).map(|k| Ok::<_, QError>(x.get(k, i).conj() * ax.get(k, j))),
            )?;
            if !value.is_finite() {
                return Err(numeric("nonfinite Hermitian congruence"));
            }
            let value = if i == j {
                ComplexOf::real(value.re)
            } else {
                value
            };
            out.set(i, j, value);
            out.set(j, i, value.conj());
        }
    }
    ctx.check_cancelled()?;
    Ok(out)
}

/// Storage of one matrix at the scalar's full width, derivative channels included.
fn bytes<R: Real>(rows: usize, cols: usize) -> Result<u64> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(ComplexOf::<R>::SIZE))
        .filter(|&n| isize::try_from(n).is_ok())
        .map(|n| n as u64)
        .ok_or_else(|| invalid("complex matrix size overflow"))
}
fn magnitude(z: C) -> f64 {
    z.re.hypot(z.im)
}
fn finite<R: Real + SampleScalar>(ctx: &Ctx, a: &Matrix<ComplexOf<R>>) -> Result<()> {
    ctx.check_cancelled()?;
    for chunk in a.as_slice().chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|&z| !z.is_finite()) {
            return Err(numeric("nonfinite complex matrix"));
        }
    }
    Ok(())
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "tensor.hermitian".into(),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "Hermitian algebra".into(),
        message: message.into(),
    }
}
