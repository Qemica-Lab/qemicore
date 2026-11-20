//! A differentiable split of a real symmetric matrix into two invariant
//! subspaces: the one spectral operation in this crate that carries a
//! derivative.
//!
//! # What is differentiable, and what is not
//!
//! [`crate::linalg::eigh`] is `f64`-only on purpose. An eigenvector has no
//! derivative inside a degenerate eigenvalue, and its sign is a convention on
//! values ([`crate::linalg::fix_phase`]) that flips where a pivot ties. What
//! does have a derivative is the *subspace* spanned by a group of eigenvectors,
//! as long as the group is separated from the rest of the spectrum by a gap:
//! its projector is a smooth function of the matrix whatever happens inside
//! the group. [`invariant_split`] differentiates exactly that and nothing
//! finer. It takes one cut through the ascending spectrum, needs the one gap at
//! that cut, and is indifferent to degeneracy on either side of it.
//!
//! # The recursion
//!
//! At `f64` the split is `eigh`: the lower frame is its first `split` columns,
//! the upper frame the rest, and the two block matrices are the eigenvalues on
//! a diagonal. A [`Dual`] level `A = A₀ + A₁ε` splits `A₀` first, in the
//! coefficient scalar, and then applies first-order perturbation theory in
//! that scalar's arithmetic. With `L₀`, `U₀` the frames and `M_L`, `M_U` the
//! blocks of `A₀`:
//!
//! ```text
//! X M_L − M_U X = U₀ᵀ A₁ L₀          (one Sylvester equation, block against block)
//! L = L₀ + U₀ X ε                     U = U₀ − L₀ Xᵀ ε
//! LᵀAL = M_L + L₀ᵀ A₁ L₀ ε            UᵀAU = M_U + U₀ᵀ A₁ U₀ ε
//! ```
//!
//! The Sylvester equation recurses the same way, and at `f64` both blocks are
//! diagonal, so its solution is one division per entry by a difference of an
//! upper and a lower eigenvalue. Those differences are bounded below by the
//! gap, which is the only small denominator the whole recursion ever forms.
//!
//! # The gauge is transported, and only gauge-invariant results are certified
//!
//! A frame of an invariant subspace is defined up to an orthogonal rotation
//! within the subspace, and that rotation may depend on the parameters. The
//! recursion fixes it by `L₀ᵀ L₁ = 0` at every level: the frame is *parallel
//! transported*, moving only out of its own subspace. This is not the gauge of
//! the eigenvectors. The value channel of a frame is `eigh`'s eigenvectors, bit
//! for bit; its derivative channels are **not** the derivatives of those
//! eigenvectors, which rotate inside the block as well and need the gaps
//! inside it. Likewise the block matrix has the eigenvalues on its diagonal in
//! the value channel and a full symmetric matrix in the derivative channels.
//! [`InvariantSplit::gauge`] names the convention in the result.
//!
//! What does not depend on the gauge is what the tests hold and what a caller
//! may rely on:
//!
//! - the block projectors `L Lᵀ` and `U Uᵀ` ([`InvariantSplit::lower_projector`]),
//!   and so any `Tr(P B)` or `P B P`;
//! - the spectrum of each block as a set, through its symmetric functions:
//!   `Tr(M)`, `Tr(M²)`, …;
//! - the defining identities `LᵀL = 1`, `LᵀU = 0`, `A L = L (LᵀAL)` in every
//!   scalar channel.
//!
//! Parallel transport has curvature. With two directions, the mixed second
//! derivative of a *frame* (and of a block matrix) depends on which direction
//! is the outer [`Dual`] level: the two nesting orders differ by a rotation
//! inside the subspace, `L₀ (X₂ᵀX₁ − X₁ᵀX₂)`. The projectors and the symmetric
//! functions agree in both orders. A caller that needs the frames themselves to
//! second order needs a gauge this module does not supply.
//!
//! # Guards
//!
//! The gap is judged on values, like every screening decision in a dual
//! kernel, so the `f64` call and the dual call accept and refuse the same
//! matrices. The *input* is validated in every scalar channel: each must be
//! finite and exactly symmetric, as the derivative of a symmetric path is. An
//! asymmetric tangent would otherwise give a plausible, wrong derivative, since
//! the perturbation identities above use `A₁ᵀ = A₁`.
//!
//! The caller's floor is not the only thing a gap has to clear. The frames are
//! the eigensolver's, and the eigensolver is accurate to a point: its rounding,
//! of order `n ε ‖A‖`, and whatever coupling it left between the two subspaces
//! when it stopped. The solver for dimensions up to 32 stops on an *absolute*
//! off-diagonal of `1e-14` and leaves any smaller coupling where it found it,
//! so a matrix that small, or two eigenvalues that close, come back with frames
//! that are not an invariant subspace at all. The split therefore measures the
//! coupling its frames leave across the cut ([`InvariantSplit::residual`]) and
//! refuses a gap that does not stand [`RESOLUTION`] clear of it, whatever floor
//! the caller set: see [`gap_resolution`]. That is a limit of the solver
//! underneath, not a default the caller's [`Gap`] replaces.
//!
//! No continuity is claimed across a refused gap, and none along a path on
//! which the frames' value-level sign convention flips: the projectors are
//! continuous there and the frames are not.
//!
//! # Reach
//!
//! Nothing in the workspace calls this yet. It is a tested kernel with no
//! consumer, and no method depends on it.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::basis::SampleScalar;
use crate::dense::Matrix;
use crate::dual::{Certificate, Dual, Real};
use crate::linalg;
use crate::scalar::Scalar;
use crate::workspace::Reservation;

/// Derivative orders [`invariant_split`] is certified to.
///
/// The measure at order `k` is the absolute error of an entry of the `k`-th
/// directional derivative of a block projector, per unit of
/// `max(1, ‖A‖, residual / ε) / gap` and of the direction sizes over the gap:
/// `‖A₁‖ / gap` at first order, and `‖A₁‖ ‖A₂‖ / gap² + ‖A₁₂‖ / gap` at second,
/// where `A₁₂` is the path's own mixed derivative. `‖A‖` is the largest
/// eigenvalue magnitude, the direction norms are Frobenius, `ε` is
/// [`f64::EPSILON`] and `residual` is [`InvariantSplit::residual`], the
/// coupling the eigensolver left across the cut.
///
/// The first factor is the accuracy of the split underneath, in units of `ε`,
/// carried over the gap once more by the Sylvester division. Where the
/// eigensolver converged to rounding its first two terms decide. The third is
/// there because the solver for dimensions up to 32 does not always do so: it
/// stops on an absolute off-diagonal of `1e-14`, some `45 ε`, and leaves a
/// smaller coupling in place. Frames that are off by `residual / gap` give a
/// projector derivative off by `√2` and `4` times that, in this unit, at first
/// and second order on the 2×2 avoided crossing; the figure allows `9`. Without
/// the third term the figure does not hold there, by a factor of up to 20.
///
/// The figure is what `tests/spectral_real.rs` holds, against projectors with a
/// closed form. Without the residual term, which is the stricter claim: rotated
/// families `Q(t) D(t) Q(t)ᵀ` of dimension 6 and 40, with eigenvalues
/// degenerate inside a block at a gap of order one and with the gap at the cut
/// narrowed from `1e-2` to `1e-6`, and the 2×2 avoided crossing with a coupling
/// of `1e-6` down to a gap of `2e-6`. With it: the 2×2 crossing with a coupling
/// of `5e-15`, `9e-15` and `1e-14`, and a rotated family of dimension 6 whose
/// nine couplings across the cut are all below the solver's stop, at gaps from
/// `1e-2` to `1e-6`. It is not a bound in the dimension, and it says nothing
/// about the frames themselves, whose mixed derivative is gauge-dependent (see
/// the module documentation). The ceiling is the order the tests reach, not a
/// measured failure above it.
pub const INVARIANT_SPLIT_CERTIFICATE: Certificate = Certificate::new(
    "qemicore_tensor::spectral::invariant_split",
    &[2e-15, 2e-15],
);

/// Live matrices [`invariant_split_workspace_bytes`] quotes, in units of one
/// `n × n` matrix at the scalar's full width.
///
/// Counted, not measured. One [`Dual`] level holds the two halves of its input
/// (one unit), the coefficient-level frames and blocks (at most one), their
/// transposes, the two `A₁` products, the three projected blocks and the two
/// frame tangents (half a unit each, twice that while a tangent is being
/// symmetrised or negated), the Sylvester solution and its transpose (an eighth
/// each), and the joined result (two): under eight. The Sylvester recursion
/// below it adds less than two, and the split of the coefficient level runs
/// with only the input halves live and at half the width, so it fits inside
/// the same figure. The `f64` level holds the eigensolver's three copies, its
/// own frames and blocks, and the scratch of the residual across the cut (a
/// product, a transposed frame and two copies of the coupling: under a unit and
/// a half).
const WORKSPACE_MATRICES: u64 = 12;

/// The largest ratio of the eigensolver's accuracy at the cut to the gap that
/// [`invariant_split`] accepts: see [`gap_resolution`].
///
/// Frames that are off by an angle `θ` from an invariant subspace give a
/// projector off by `θ`, and derivatives of it off by `θ` of their own size.
/// This is that angle, so it is the relative accuracy the split is left with at
/// worst by the solver alone: six digits. It belongs to the `f64` eigensolver
/// underneath and is fixed here. It is not a default: a caller's [`Gap`] is
/// applied as well and can only ask for more.
pub const RESOLUTION: f64 = 1e-6;

/// The narrowest eigenvalue separation at the cut that the eigensolver's
/// result supports, for an `n × n` matrix of largest eigenvalue magnitude
/// `norm` whose frames leave a coupling `residual` across the cut.
///
/// It is `(residual + n ε ‖A‖) / RESOLUTION`. The first term is measured, and
/// is what catches a coupling the solver left in place because it lay below
/// its stopping tolerance. The second is the scale of the solver's rounding,
/// which the measurement cannot see below: the residual is formed from the same
/// frames in the same arithmetic, and is exactly zero for a diagonal matrix
/// whose two eigenvalues at the cut differ by one ulp. A separation at or below
/// this figure is refused by [`invariant_split`] whatever floor the caller
/// set, and [`InvariantSplit::gap_resolution`] reports it.
#[must_use]
pub fn gap_resolution(n: usize, norm: f64, residual: f64) -> f64 {
    (residual + n as f64 * f64::EPSILON * norm) / RESOLUTION
}

/// The smallest eigenvalue separation across the cut that [`invariant_split`]
/// accepts. There is no default: the caller states both terms.
///
/// The floor is `max(absolute, relative · ‖A‖)`, with `‖A‖` the largest
/// eigenvalue magnitude, and a separation at or below it is refused. Both
/// terms must be finite and non-negative, and one of them positive: the floor
/// is the caller's statement of how close two groups of eigenvalues may come
/// and still be two groups, and zero states nothing.
///
/// The floor is a statement about the problem, not a guard against the
/// eigensolver's own accuracy. A floor far below what the solver resolves
/// (`f64::MIN_POSITIVE`, or a relative term on a matrix of norm `1e-14`) admits
/// nothing by itself: [`gap_resolution`] is applied as well.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gap {
    /// The floor as a fraction of the largest eigenvalue magnitude.
    pub relative: f64,
    /// The floor in the matrix's own units.
    pub absolute: f64,
}

/// The convention that fixes a frame within its subspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Gauge {
    /// `L₀ᵀ L₁ = 0` at every [`Dual`] level: the derivative of a frame has no
    /// component inside the frame's own subspace. The value channel is the
    /// eigenvectors of [`crate::linalg::eigh`]; the derivative channels are not
    /// the derivatives of those eigenvectors. Mixed derivatives of the frame
    /// depend on the nesting order of the scalar.
    Transported,
}

impl Gauge {
    /// The name, as a result document would carry it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Transported => "transported",
        }
    }
}

/// Two complementary invariant subspaces of a symmetric matrix `A`, as
/// orthonormal frames and the blocks of `A` in them.
///
/// `A lower = lower · lower_block`, `A upper = upper · upper_block`, and
/// `[lower upper]` is orthogonal, in every scalar channel. Frames and blocks
/// are in the [`Gauge`] named by [`Self::gauge`]; only gauge-invariant
/// contractions of them are certified (see the module documentation).
#[derive(Debug, Clone, PartialEq)]
pub struct InvariantSplit<T: Scalar = f64> {
    /// `n × split` frame of the subspace of the `split` lowest eigenvalues.
    pub lower: Matrix<T>,
    /// `n × (n − split)` frame of the complementary subspace.
    pub upper: Matrix<T>,
    /// `lowerᵀ A lower`, symmetric in every channel. Its value channel is the
    /// lower eigenvalues, ascending, on the diagonal.
    pub lower_block: Matrix<T>,
    /// `upperᵀ A upper`, symmetric in every channel. Its value channel is the
    /// upper eigenvalues, ascending, on the diagonal.
    pub upper_block: Matrix<T>,
    /// The gauge of the frames and blocks.
    pub gauge: Gauge,
    /// The eigenvalue separation across the cut, on values: the smallest
    /// denominator the recursion divided by. `None` when one block is empty
    /// and nothing was separated. A diagnostic of conditioning, not an error
    /// bound.
    pub gap: Option<f64>,
    /// The floor the separation was held above, `max(absolute, relative · ‖A‖)`
    /// of the caller's [`Gap`].
    pub gap_floor: f64,
    /// The coupling the eigensolver's frames leave across the cut, on values:
    /// the Frobenius norm of `upperᵀ A lower`, which is zero for an exact
    /// invariant subspace. The returned subspace is off by about
    /// `residual / gap`, and so are its derivatives, relative to their size.
    /// At rounding level for a converged solve, and as large as the solver's
    /// absolute stop where a smaller coupling was left in place. `None` when
    /// one block is empty. A diagnostic, and the third term of the unit
    /// [`INVARIANT_SPLIT_CERTIFICATE`] is stated in.
    pub residual: Option<f64>,
    /// The separation the eigensolver's result supports, which the gap was
    /// also held above: [`gap_resolution`] of this matrix and
    /// [`Self::residual`]. `None` when one block is empty.
    pub gap_resolution: Option<f64>,
}

impl<T: Real> InvariantSplit<T> {
    /// The projector `L Lᵀ` onto the lower subspace: gauge-invariant, and the
    /// quantity [`INVARIANT_SPLIT_CERTIFICATE`] is stated for.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] only if the public fields were replaced by
    /// matrices of inconsistent shape.
    pub fn lower_projector(&self) -> Result<Matrix<T>> {
        self.lower.matmul(&self.lower.transpose())
    }

    /// The projector `U Uᵀ` onto the upper subspace: gauge-invariant.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] only if the public fields were replaced by
    /// matrices of inconsistent shape.
    pub fn upper_projector(&self) -> Result<Matrix<T>> {
        self.upper.matmul(&self.upper.transpose())
    }
}

mod sealed {
    /// Passed to the recursion steps of [`super::Spectral`] and constructible
    /// only in this module, so the steps cannot be called around the
    /// validation in [`super::invariant_split`].
    #[derive(Debug, Clone, Copy)]
    pub struct Validated(pub(super) ());
}

/// A scalar [`invariant_split`] can be taken over: `f64`, and [`Dual`] of any
/// such scalar.
///
/// The methods are the two recursion steps. They take a token only this
/// module can make, so the trait cannot be implemented or driven from outside
/// it; call [`invariant_split`].
pub trait Spectral: Real + SampleScalar {
    /// One level of the split, for an input [`invariant_split`] has validated.
    ///
    /// # Errors
    /// As [`invariant_split`], less its input validation.
    #[doc(hidden)]
    fn split(
        token: sealed::Validated,
        ctx: &Ctx,
        a: &Matrix<Self>,
        split: usize,
        gap: Gap,
    ) -> Result<InvariantSplit<Self>>;

    /// `X` with `X · lower − upper · X = rhs`, for blocks returned by
    /// [`Self::split`], whose `f64` channel is diagonal.
    ///
    /// # Errors
    /// Propagates cancellation and shape errors.
    #[doc(hidden)]
    fn sylvester(
        token: sealed::Validated,
        ctx: &Ctx,
        lower: &Matrix<Self>,
        upper: &Matrix<Self>,
        rhs: &Matrix<Self>,
    ) -> Result<Matrix<Self>>;
}

impl Spectral for f64 {
    fn split(
        _: sealed::Validated,
        ctx: &Ctx,
        a: &Matrix<Self>,
        split: usize,
        gap: Gap,
    ) -> Result<InvariantSplit<Self>> {
        let n = a.rows();
        let (values, vectors) = linalg::eigh(ctx, a)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(numeric("unrepresentable eigenvalue"));
        }
        let norm = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let floor = gap.absolute.max(gap.relative * norm);
        let found = (split > 0 && split < n).then(|| values[split] - values[split - 1]);
        if let Some(found) = found {
            // `eigh` sorts ascending, so the separation is never negative. A
            // separation of exactly zero is refused by any floor, but an exact
            // degeneracy of the matrix need not come back as one: for anything
            // but a diagonal input the two eigenvalues differ by rounding, and
            // it is the resolution below that refuses them.
            if found <= floor || !floor.is_finite() {
                return Err(QError::Unsupported {
                    what: format!(
                        "an invariant-subspace split across an eigenvalue gap of {found:e} \
                         (between eigenvalues {} and {split} of {n})",
                        split - 1
                    ),
                    hint: Some(format!(
                        "the gap is at or below the caller's floor {floor:e} (relative {:e} of \
                         the largest eigenvalue magnitude {norm:e}, absolute {:e}); the two \
                         subspaces and their derivatives are not separately defined there. Cut \
                         the spectrum at a wider gap or treat both sides as one block",
                        gap.relative, gap.absolute
                    )),
                });
            }
        }

        let mut lower = Matrix::zeros(n, split);
        let mut upper = Matrix::zeros(n, n - split);
        let mut lower_block = Matrix::zeros(split, split);
        let mut upper_block = Matrix::zeros(n - split, n - split);
        for (j, &value) in values.iter().enumerate() {
            let (frame, block, col) = if j < split {
                (&mut lower, &mut lower_block, j)
            } else {
                (&mut upper, &mut upper_block, j - split)
            };
            for i in 0..n {
                frame.set(i, col, vectors.get(i, j));
            }
            block.set(col, col, value);
        }

        let mut residual = None;
        let mut resolution = None;
        if let Some(found) = found {
            // What the frames leave of `a` between the two subspaces. Judged
            // against the gap whatever the caller's floor: below this the
            // frames are not an invariant subspace, and the recursion above
            // would differentiate something else.
            ctx.check_cancelled()?;
            let coupling = upper.transpose().matmul(&a.matmul(&lower)?)?;
            let left = frobenius(&coupling);
            let needed = gap_resolution(n, norm, left);
            if found <= needed || !needed.is_finite() {
                return Err(QError::Unsupported {
                    what: format!(
                        "an invariant-subspace split across an eigenvalue gap of {found:e} \
                         (between eigenvalues {} and {split} of {n}) that the eigensolver does \
                         not resolve",
                        split - 1
                    ),
                    hint: Some(format!(
                        "the eigensolver's frames leave a coupling of {left:e} across the cut \
                         and round at about {:e} (n ε ‖A‖, ‖A‖ = {norm:e}); a gap at or below \
                         {needed:e}, their sum over the resolution {RESOLUTION:e}, is refused \
                         whatever floor is set, because the frames are not an invariant \
                         subspace to that accuracy and a derivative taken from them would be \
                         wrong. Cut the spectrum at a wider gap or treat both sides as one block",
                        n as f64 * f64::EPSILON * norm
                    )),
                });
            }
            residual = Some(left);
            resolution = Some(needed);
        }
        Ok(InvariantSplit {
            lower,
            upper,
            lower_block,
            upper_block,
            gauge: Gauge::Transported,
            gap: found,
            gap_floor: floor,
            residual,
            gap_resolution: resolution,
        })
    }

    fn sylvester(
        _: sealed::Validated,
        ctx: &Ctx,
        lower: &Matrix<Self>,
        upper: &Matrix<Self>,
        rhs: &Matrix<Self>,
    ) -> Result<Matrix<Self>> {
        ctx.check_cancelled()?;
        // Both blocks are diagonal at this level by construction, so the
        // equation decouples: x_ij (λ_j − μ_i) = c_ij, with every λ_j below
        // every μ_i by at least the gap.
        let mut x = Matrix::zeros(rhs.rows(), rhs.cols());
        for j in 0..rhs.cols() {
            for i in 0..rhs.rows() {
                x.set(i, j, rhs.get(i, j) / (lower.get(j, j) - upper.get(i, i)));
            }
        }
        Ok(x)
    }
}

impl<R: Spectral> Spectral for Dual<R> {
    fn split(
        token: sealed::Validated,
        ctx: &Ctx,
        a: &Matrix<Self>,
        split: usize,
        gap: Gap,
    ) -> Result<InvariantSplit<Self>> {
        ctx.check_cancelled()?;
        let (a0, a1) = halves(a)?;
        let base = R::split(token, ctx, &a0, split, gap)?;
        drop(a0);
        ctx.check_cancelled()?;

        // Each product below is `O(n³)` in the coefficient scalar, the unit
        // the eigensolver checks cancellation once per: so does this.
        let lower_t = base.lower.transpose();
        let upper_t = base.upper.transpose();
        let a1_lower = a1.matmul(&base.lower)?;
        ctx.check_cancelled()?;
        let a1_upper = a1.matmul(&base.upper)?;
        ctx.check_cancelled()?;
        // The block tangents are symmetric up to rounding because `A₁` is;
        // they are made exactly so, which keeps a returned block admissible
        // as the input of a further split.
        let lower_block_1 = symmetrized(&lower_t.matmul(&a1_lower)?);
        ctx.check_cancelled()?;
        let upper_block_1 = symmetrized(&upper_t.matmul(&a1_upper)?);
        ctx.check_cancelled()?;
        let coupling = upper_t.matmul(&a1_lower)?;

        let x = R::sylvester(token, ctx, &base.lower_block, &base.upper_block, &coupling)?;
        ctx.check_cancelled()?;
        let lower_1 = base.upper.matmul(&x)?;
        ctx.check_cancelled()?;
        let upper_1 = negated(&base.lower.matmul(&x.transpose())?)?;
        ctx.check_cancelled()?;

        Ok(InvariantSplit {
            lower: joined(&base.lower, &lower_1)?,
            upper: joined(&base.upper, &upper_1)?,
            lower_block: joined(&base.lower_block, &lower_block_1)?,
            upper_block: joined(&base.upper_block, &upper_block_1)?,
            gauge: base.gauge,
            gap: base.gap,
            gap_floor: base.gap_floor,
            residual: base.residual,
            gap_resolution: base.gap_resolution,
        })
    }

    fn sylvester(
        token: sealed::Validated,
        ctx: &Ctx,
        lower: &Matrix<Self>,
        upper: &Matrix<Self>,
        rhs: &Matrix<Self>,
    ) -> Result<Matrix<Self>> {
        ctx.check_cancelled()?;
        let (lower_0, lower_1) = halves(lower)?;
        let (upper_0, upper_1) = halves(upper)?;
        let (rhs_0, rhs_1) = halves(rhs)?;
        // X₀ M_L⁰ − M_U⁰ X₀ = C₀, then the same operator on the first-order
        // right-hand side C₁ − X₀ M_L¹ + M_U¹ X₀.
        let x0 = R::sylvester(token, ctx, &lower_0, &upper_0, &rhs_0)?;
        let rhs_1 = rhs_1.axpy(-R::ONE, &x0.matmul(&lower_1)?)?;
        ctx.check_cancelled()?;
        let rhs_1 = rhs_1.axpy(R::ONE, &upper_1.matmul(&x0)?)?;
        let x1 = R::sylvester(token, ctx, &lower_0, &upper_0, &rhs_1)?;
        joined(&x0, &x1)
    }
}

/// Bytes [`invariant_split`] reserves for the call at dimension `n`: its
/// scratch at every nesting level and the frames and blocks it returns, at the
/// scalar's full width ([`Scalar::SIZE`]), derivative channels included.
///
/// The figure is twelve `n × n` matrices and eight length-`n` vectors of `T`
/// and a fixed overhead, counted from the recursion and not measured; it is at
/// least the accounting threshold, so the call is charged at every dimension.
/// The input is excluded. The reservation is released on return, after which
/// the returned matrices are the caller's to budget.
///
/// # Errors
/// Refuses byte or address-space overflow.
pub fn invariant_split_workspace_bytes<T: Spectral>(n: usize) -> Result<u64> {
    let size = T::SIZE as u64;
    let n = n as u64;
    n.checked_mul(n)
        .and_then(|entries| entries.checked_mul(size))
        .and_then(|matrix| matrix.checked_mul(WORKSPACE_MATRICES))
        .and_then(|v| v.checked_add(n.checked_mul(size)?.checked_mul(8)?))
        .and_then(|v| v.checked_add(4096))
        .filter(|&v| isize::try_from(v).is_ok())
        .map(|v| v.max(1 << 20))
        .ok_or_else(|| invalid("a", "invariant split size overflow"))
}

/// Split a real symmetric matrix into the invariant subspace of its `split`
/// lowest eigenvalues and the complementary one, with derivatives.
///
/// Returns orthonormal frames of the two subspaces and the blocks of `a` in
/// them, in the transported [`Gauge`]. At `f64` this is
/// [`crate::linalg::eigh`] cut at `split`, and the value channel of a dual
/// call is that result bit for bit. Each [`Dual`] level then applies exact
/// first-order perturbation theory in its coefficient arithmetic; see the
/// module documentation for the equations, for which contractions of the
/// result are gauge-invariant, and for why the mixed second derivative of a
/// frame depends on the nesting order of `T`.
///
/// Only the one gap at the cut is needed. Eigenvalues may coincide, or cross
/// along the path, inside either block. `split` of zero or `n` is the trivial
/// split with one empty block; there is then no gap to judge and
/// [`InvariantSplit::gap`] is `None`.
///
/// The gap, and the dispatch between the two `f64` eigensolvers, are decided
/// on values. The input is validated in every scalar channel. `eigh`'s own
/// symmetry tolerance never applies, because exact symmetry is required first.
///
/// The gap has two things to clear: the caller's floor, and
/// [`gap_resolution`], which is what the eigensolver's frames support. The
/// second does not depend on the first. [`InvariantSplit::residual`] reports
/// the coupling the frames leave across the cut, and the certificate is stated
/// in a unit that carries it.
///
/// ```
/// use qemicore_common::ctx::Ctx;
/// use qemicore_tensor::dense::Matrix;
/// use qemicore_tensor::dual::Dual;
/// use qemicore_tensor::spectral::{Gap, invariant_split};
///
/// // A(t) = [[t, 1], [1, −t]] at t = 0, seeded along t: eigenvalues ∓r with
/// // r = √(t² + 1), and the lower projector is (1 − A/r)/2.
/// let t = Dual::variable(0.0);
/// let one = Dual::constant(1.0);
/// let a = Matrix::from_col_major(2, 2, vec![t, one, one, -t])?;
/// let gap = Gap { relative: 1e-6, absolute: 0.0 };
/// let split = invariant_split(&Ctx::new(), &a, 1, gap)?;
/// // The eigenvalue is stationary at the closest approach …
/// assert!(split.lower_block.get(0, 0).derivative.abs() < 1e-14);
/// // … and the subspace is turning: dP₀₀/dt = −1/2.
/// let projector = split.lower_projector()?;
/// assert!((projector.get(0, 0).derivative + 0.5).abs() < 1e-14);
/// # Ok::<(), qemicore_common::QError>(())
/// ```
///
/// # Memory and cancellation
///
/// [`invariant_split_workspace_bytes`] is reserved for the duration of the
/// call. Cancellation is checked at every nesting level, on both recursions,
/// between the matrix products of a level, and inside the eigensolver.
///
/// # Errors
/// Returns [`QError::Unsupported`] if `T` carries a derivative order above
/// [`INVARIANT_SPLIT_CERTIFICATE`], decided before the matrix is inspected,
/// or if the eigenvalue separation at the cut is at or below the floor `gap`
/// sets or at or below [`gap_resolution`]. Returns [`QError::InvalidInput`] naming `tensor.spectral.a`,
/// `tensor.spectral.split` or `tensor.spectral.gap` if `a` is not square, is
/// not finite or not exactly symmetric in some scalar channel, if `split`
/// exceeds the dimension, or if `gap` is not a usable floor. Returns
/// [`QError::MemoryExceeded`] if the workspace does not fit,
/// [`QError::Numeric`] if the eigensolver fails or the result is not finite,
/// and [`QError::Cancelled`] on cancellation.
pub fn invariant_split<T: Spectral>(
    ctx: &Ctx,
    a: &Matrix<T>,
    split: usize,
    gap: Gap,
) -> Result<InvariantSplit<T>> {
    INVARIANT_SPLIT_CERTIFICATE.admit::<T>()?;
    ctx.check_cancelled()?;
    let n = a.rows();
    if a.cols() != n {
        return Err(invalid(
            "a",
            &format!("matrix must be square, got {n}x{}", a.cols()),
        ));
    }
    if split > n {
        return Err(invalid(
            "split",
            &format!("cannot take {split} lower eigenvalues of a {n}x{n} matrix"),
        ));
    }
    let usable = |term: f64| term.is_finite() && term >= 0.0;
    if !usable(gap.relative) || !usable(gap.absolute) || (gap.relative + gap.absolute) <= 0.0 {
        return Err(invalid(
            "gap",
            "relative and absolute floors must be finite and non-negative, and one of them \
             positive",
        ));
    }
    // Every channel, not the values alone: the derivative of a symmetric path
    // is symmetric, and the perturbation identities assume it.
    for j in 0..n {
        ctx.check_cancelled()?;
        for i in 0..=j {
            let (upper, lower) = (a.get(i, j), a.get(j, i));
            if !upper.is_finite() || !lower.is_finite() {
                return Err(invalid(
                    "a",
                    &format!("element ({i},{j}) is not finite in every scalar channel"),
                ));
            }
            if upper != lower {
                return Err(invalid(
                    "a",
                    &format!(
                        "matrix must be exactly symmetric in every scalar channel, and is not at \
                         ({i},{j}); a derivative channel that is not symmetric is not the \
                         derivative of a symmetric matrix"
                    ),
                ));
            }
        }
    }

    let _memory = Reservation::new(ctx, invariant_split_workspace_bytes::<T>(n)?)?;
    let out = T::split(sealed::Validated(()), ctx, a, split, gap)?;
    for matrix in [&out.lower, &out.upper, &out.lower_block, &out.upper_block] {
        ctx.check_cancelled()?;
        if !matrix.as_slice().iter().all(|v| v.is_finite()) {
            return Err(numeric(
                "a frame or block is not finite in every scalar channel",
            ));
        }
    }
    Ok(out)
}

/// The value and derivative halves of a dual matrix.
fn halves<R: Real>(m: &Matrix<Dual<R>>) -> Result<(Matrix<R>, Matrix<R>)> {
    let value = m.as_slice().iter().map(|v| v.value).collect();
    let derivative = m.as_slice().iter().map(|v| v.derivative).collect();
    Ok((
        Matrix::from_col_major(m.rows(), m.cols(), value)?,
        Matrix::from_col_major(m.rows(), m.cols(), derivative)?,
    ))
}

/// The dual matrix with the given value and derivative halves.
fn joined<R: Real>(value: &Matrix<R>, derivative: &Matrix<R>) -> Result<Matrix<Dual<R>>> {
    if value.rows() != derivative.rows() || value.cols() != derivative.cols() {
        return Err(numeric("value and derivative halves differ in shape"));
    }
    let data = value
        .as_slice()
        .iter()
        .zip(derivative.as_slice())
        .map(|(&value, &derivative)| Dual { value, derivative })
        .collect();
    Matrix::from_col_major(value.rows(), value.cols(), data)
}

/// `(m + mᵀ) / 2` for a square matrix, exactly symmetric in every channel.
fn symmetrized<R: Real>(m: &Matrix<R>) -> Matrix<R> {
    let half = R::from_f64(0.5);
    let mut out = m.clone();
    for j in 0..m.cols() {
        for i in 0..j {
            let mean = (m.get(i, j) + m.get(j, i)) * half;
            out.set(i, j, mean);
            out.set(j, i, mean);
        }
    }
    out
}

/// Frobenius norm of a plain matrix, scaled by its largest entry so that
/// neither a matrix of entries near `1e-200` nor one near `1e200` loses it to
/// the squares: the residual of a uniformly tiny matrix must not read as zero.
fn frobenius(m: &Matrix<f64>) -> f64 {
    let scale = m.max_abs();
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let scaled: Vec<f64> = m.as_slice().iter().map(|v| v / scale).collect();
    scale * crate::reduce::dot_real(&scaled, &scaled).sqrt()
}

/// `−m`, as a new matrix.
fn negated<R: Real>(m: &Matrix<R>) -> Result<Matrix<R>> {
    Matrix::from_col_major(
        m.rows(),
        m.cols(),
        m.as_slice().iter().map(|&v| -v).collect(),
    )
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("tensor.spectral.{field}"),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "invariant_split".into(),
        message: message.into(),
    }
}
