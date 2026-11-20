//! Particle-number symmetry shifts of the Hamiltonian one-norm, `λ`.
//!
//! A phase-estimation run acts on a state of one electron number, `N`. Any
//! operator that vanishes on that sector can be subtracted from the
//! Hamiltonian without changing a single eigenvalue the run can see, and the
//! one-norm of what is left can be much smaller. Nothing here is a circuit:
//! it is a change to the coefficients *before* an encoding is costed, and the
//! existing cost models take the shifted coefficients as they take any others.
//!
//! # The two shifts
//!
//! **On the integrals** ([`shift_integrals`]). The symmetry shift of Loaiza,
//! Marefat Khah, Wiebe and Izmaylov (arXiv:2208.08272, Sec. II D and
//! Appendix C), `H_S = H − a₁N̂ − a₂N̂²`. With the two-body term written over
//! normal-ordered operators, `N̂² = Σ_pr e_pprr + N̂`, so the shift is
//!
//! ```text
//! h_pq   → h_pq − (a₁ + a₂) δ_pq
//! (pq|rs) → (pq|rs) − 2a₂ δ_pq δ_rs
//! ```
//!
//! and every eigenvalue in the `N`-electron sector moves by `a₁N + a₂N²`,
//! which is [`NumberShift::energy_offset`]. Both coefficient norms this crate
//! defines over integrals are sums of absolute values of quantities affine in
//! `(a₁, a₂)`, one group depending on `a₂` alone and the other, once `a₂` is
//! fixed, on `a₁` alone. Each is minimised *exactly* by a (weighted) median,
//! so there is no optimiser and no starting point: the source finds the same
//! two numbers by linear programming, and for the one-body step uses the
//! eigenvalues of the corrected operator where this module uses the entries
//! the chosen norm actually sums.
//!
//! **On the factors** ([`shift_factors`]). A factorized encoding squares
//! one-body operators, `½ Σ_l O(W_l)²` with `O(W) = Σ_pqσ W_pq a†_pσ a_qσ`.
//! Writing `W_l = W̃_l + α_l·1` gives `O(W_l) = O(W̃_l) + α_l N̂`, and on the
//! `N`-electron sector
//!
//! ```text
//! H = O(h̃) + ½ Σ_l [O(W̃_l)² − O(W̃_l²)] + κ
//! h̃ = h + (N − 1) Σ_l α_l W̃_l − μ·1
//! κ = ½ N(N − 1) Σ_l α_l² + μN
//! ```
//!
//! so the shifted pair `(h̃, W̃)` is an ordinary one-body operator and an
//! ordinary positive factorization, and [`crate::encoding::lambda_single`],
//! [`crate::encoding::double_factorize`] and [`crate::encoding::lambda_double`]
//! cost it unchanged. What is subtracted, less the constant `κ`, is
//!
//! ```text
//! (N̂ − N) · [Σ_l α_l O(W̃_l) + ½ Σ_l α_l² (N̂ + N − 1) + μ]
//! ```
//!
//! which does not commute with `H` but acts as zero on the sector: a shift
//! in the sense of the block-invariant symmetry shift of Loaiza and Izmaylov
//! (arXiv:2304.13772), with the per-factor `αᵗ` that Rocca *et al.*
//! (arXiv:2403.03502) carry through their compressed factorization. Other
//! sectors are *not* moved by a constant. It is also not `a₁N̂ + a₂N̂²` on the
//! tensor followed by a new factorization, which is what the published
//! small-molecule double-factorization figures used; the integration tests
//! print both.
//!
//! The corrected one-body operator of the shifted pair is
//! `T′ + (N − n) Σ_l α_l W_l` up to a multiple of the identity, so the
//! objective — the encoding's one-norm with the identity part of the one-body
//! operator removed by its median — is convex in the `α_l`. It is minimised
//! by cyclic coordinate descent with a golden-section search on each
//! coordinate, started from the better of `α = 0` and the per-factor medians,
//! and a step is taken only if it lowers the objective. Coordinate descent on
//! a non-smooth convex function can stop short of the minimum, so the result
//! is a one-norm that is *not larger* than the unshifted one, not a certified
//! minimum. At half filling, `N = n`, the coupling vanishes and the medians
//! are the exact minimiser.
//!
//! # What is not here
//!
//! No shift is offered for the tensor-hypercontraction normalization, for
//! spin or point-group symmetries, or for a truncated second factorization
//! (the objective is the untruncated one-norm; a truncation applied afterwards
//! is the caller's, and is not covered by the non-increase guarantee). The
//! orbital-optimised and anticommuting-grouping norms of the first source are
//! not computed.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

use crate::encoding::{self, EncodingLambda};
use crate::hamiltonian;

/// Golden-section evaluations per coordinate: the bracket shrinks by
/// `0.618⁶⁴ ≈ 4·10⁻¹⁴`, past which an `f64` objective cannot tell two points
/// apart.
const GOLDEN_STEPS: usize = 64;

/// Whether to shift, and for which electron number.
///
/// The default is [`SymmetryShift::Off`], under which every function of this
/// module returns its inputs bit for bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SymmetryShift {
    /// No shift: the coefficients are returned unchanged.
    #[default]
    Off,
    /// Shift for the sector of this many electrons, both spins together.
    ParticleNumber {
        /// Electrons in the space the integrals span.
        electrons: usize,
    },
}

/// Which coefficient norm over the integrals a shift minimises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoefficientNorm {
    /// [`crate::hamiltonian::lambda`]: `2 Σ|h_pq| + 2 Σ|(pq|rs)|`.
    Monomial,
    /// [`lambda_pauli`]: the one-norm of the Jordan–Wigner Pauli expansion.
    Pauli,
}

/// Which factorized encoding's one-norm a factor shift minimises.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorNorm {
    /// [`crate::encoding::lambda_single`]: entrywise norms.
    Single,
    /// [`crate::encoding::lambda_double`]: eigenvalue norms.
    Double,
}

/// The shift `a₁N̂ + a₂N̂²` subtracted from a Hamiltonian.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NumberShift {
    /// The electron number the offset is evaluated at; zero when unshifted.
    pub electrons: usize,
    /// `a₁`, in Hartree.
    pub linear: f64,
    /// `a₂`, in Hartree.
    pub quadratic: f64,
    /// `a₁N + a₂N²`: add it to an eigenvalue of the shifted Hamiltonian in
    /// the `N`-electron sector to recover the unshifted one.
    pub energy_offset: f64,
}

impl NumberShift {
    const NONE: Self = Self {
        electrons: 0,
        linear: 0.0,
        quadratic: 0.0,
        energy_offset: 0.0,
    };
}

/// Integrals after [`shift_integrals`], with the shift and both norms.
#[derive(Debug, Clone, PartialEq)]
pub struct ShiftedIntegrals {
    /// `h_pq − (a₁ + a₂) δ_pq`.
    pub one_body: Matrix<f64>,
    /// `(pq|rs) − 2a₂ δ_pq δ_rs`, flat and `n⁴`.
    pub two_body: Vec<f64>,
    /// What was subtracted.
    pub shift: NumberShift,
    /// The chosen norm of the integrals supplied.
    pub lambda_before: f64,
    /// The chosen norm of the integrals returned; never above `lambda_before`.
    pub lambda_after: f64,
}

/// The one-norm of the Jordan–Wigner Pauli expansion, in its two parts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauliLambda {
    /// `Σ_pq |T′_pq|`, the two-Majorana terms.
    pub one_body: f64,
    /// `½ Σ_{p>r,q>s} |(pq|rs) − (ps|rq)| + ¼ Σ_pqrs |(pq|rs)|`, the
    /// four-Majorana terms.
    pub two_body: f64,
    /// Spatial orbitals the Hamiltonian was built over.
    pub orbitals: usize,
}

impl PauliLambda {
    /// The total, identity coefficient excluded.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.one_body + self.two_body
    }
}

/// The one-norm of the Pauli-product decomposition of the Hamiltonian.
///
/// Eq. (12) of Loaiza *et al.* (arXiv:2208.08272), which is the Majorana
/// result of Koridon *et al.* (Phys. Rev. Research 3, 033127), rewritten from
/// that paper's `g̃ = ½(pq|rs)` to chemists' integrals:
///
/// ```text
/// λ_P = Σ_pq |T′_pq| + ½ Σ_{p>r, q>s} |(pq|rs) − (ps|rq)| + ¼ Σ_pqrs |(pq|rs)|
/// ```
///
/// with `T′` of [`crate::encoding::corrected_one_body`]. The identity's
/// coefficient is excluded, as an energy offset costs nothing to encode. The
/// expression is the Pauli one-norm only for real integrals with the full
/// eightfold symmetry, which is therefore required.
///
/// # Errors
/// Returns [`QError::Numeric`] for mismatched shapes or non-finite values and
/// [`QError::InvalidInput`] for integrals without the eightfold symmetry.
pub fn lambda_pauli(one_body: &Matrix<f64>, two_body: &[f64]) -> Result<PauliLambda> {
    // Shapes and finiteness, by the function whose refusals these are.
    hamiltonian::lambda(one_body, two_body)?;
    let n = one_body.rows();
    let at = |p: usize, q: usize, r: usize, s: usize| two_body[((p * n + q) * n + r) * n + s];
    let mut symmetric = one_body.is_symmetric(SYMMETRY_TOLERANCE);
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let value = at(p, q, r, s);
                    symmetric &= (value - at(q, p, r, s)).abs() <= SYMMETRY_TOLERANCE
                        && (value - at(r, s, p, q)).abs() <= SYMMETRY_TOLERANCE;
                }
            }
        }
    }
    if !symmetric {
        return Err(QError::InvalidInput {
            field: "symmetry_shift.integrals".into(),
            message: "the Pauli one-norm formula holds for a symmetric one-body matrix and \
                      two-body integrals with (pq|rs) = (qp|rs) = (rs|pq)"
                .into(),
        });
    }
    let corrected = encoding::corrected_one_body(one_body, two_body)?;
    let one = corrected.as_slice().iter().map(|t| t.abs()).sum();
    let mut two = 0.0;
    for value in two_body {
        two += 0.25 * value.abs();
    }
    for p in 0..n {
        for r in 0..p {
            for q in 0..n {
                for s in 0..q {
                    two += 0.5 * (at(p, q, r, s) - at(p, s, r, q)).abs();
                }
            }
        }
    }
    Ok(PauliLambda {
        one_body: one,
        two_body: two,
        orbitals: n,
    })
}

/// Tolerance of the symmetry checks, the one [`Matrix::is_symmetric`] is
/// given elsewhere in this crate.
const SYMMETRY_TOLERANCE: f64 = 1e-9;

/// Subtract `a₁N̂ + a₂N̂²` from the integrals, with `(a₁, a₂)` the exact
/// minimiser of the chosen coefficient norm.
///
/// `one_body` is `h_pq` over spatial orbitals and `two_body` is `(pq|rs)` in
/// chemists' notation, flat and `n⁴`, as [`crate::hamiltonian::lambda`] takes
/// them. Under [`SymmetryShift::Off`], or when no shift lowers the norm, the
/// integrals come back bit for bit with a zero shift.
///
/// `a₂` is the weighted median of the two-body quantities the shift moves —
/// `(pp|rr)` for [`CoefficientNorm::Monomial`]; `(pp|rr)` with weight `¼` and
/// `(pp|rr) − (pr|rp)`, `p > r`, with weight `½` for
/// [`CoefficientNorm::Pauli`] — and `a₁` then places the median diagonal
/// entry of the one-body operator that norm sums (`h`, or `T′`) at zero.
/// An even count leaves an interval of minimisers; the upper middle element
/// is taken, which makes one coefficient exactly zero.
///
/// The shifted two-body array is in general not positive semidefinite as a
/// supermatrix, so it is not an input for a Cholesky factorization; a
/// factorized encoding is shifted by [`shift_factors`] instead.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an electron number of zero or above
/// the spin-orbital count, and the errors of the chosen norm.
pub fn shift_integrals(
    shift: SymmetryShift,
    norm: CoefficientNorm,
    one_body: &Matrix<f64>,
    two_body: &[f64],
) -> Result<ShiftedIntegrals> {
    let measure = |h: &Matrix<f64>, g: &[f64]| -> Result<f64> {
        Ok(match norm {
            CoefficientNorm::Monomial => hamiltonian::lambda(h, g)?.total(),
            CoefficientNorm::Pauli => lambda_pauli(h, g)?.total(),
        })
    };
    let lambda_before = measure(one_body, two_body)?;
    let unshifted = || ShiftedIntegrals {
        one_body: one_body.clone(),
        two_body: two_body.to_vec(),
        shift: NumberShift::NONE,
        lambda_before,
        lambda_after: lambda_before,
    };
    let SymmetryShift::ParticleNumber { electrons } = shift else {
        return Ok(unshifted());
    };
    let n = one_body.rows();
    check_electrons(electrons, n)?;
    let at = |p: usize, q: usize, r: usize, s: usize| two_body[((p * n + q) * n + r) * n + s];

    let mut weighted = Vec::with_capacity(2 * n * n);
    for p in 0..n {
        for r in 0..n {
            match norm {
                CoefficientNorm::Monomial => weighted.push((at(p, p, r, r), 1.0)),
                CoefficientNorm::Pauli => {
                    weighted.push((at(p, p, r, r), 0.25));
                    if p > r {
                        weighted.push((at(p, p, r, r) - at(p, r, r, p), 0.5));
                    }
                }
            }
        }
    }
    let two_shift = weighted_median(&mut weighted);
    let mut shifted_two = two_body.to_vec();
    for p in 0..n {
        for r in 0..n {
            shifted_two[((p * n + p) * n + r) * n + r] -= two_shift;
        }
    }
    let summed = match norm {
        CoefficientNorm::Monomial => one_body.clone(),
        CoefficientNorm::Pauli => encoding::corrected_one_body(one_body, &shifted_two)?,
    };
    let one_shift = median(diagonal(&summed));
    let mut shifted_one = one_body.clone();
    for p in 0..n {
        shifted_one.set(p, p, one_body.get(p, p) - one_shift);
    }

    let lambda_after = measure(&shifted_one, &shifted_two)?;
    if lambda_after.is_nan() || lambda_after >= lambda_before {
        return Ok(unshifted());
    }
    let quadratic = 0.5 * two_shift;
    let linear = one_shift - quadratic;
    let count = electrons as f64;
    Ok(ShiftedIntegrals {
        one_body: shifted_one,
        two_body: shifted_two,
        shift: NumberShift {
            electrons,
            linear,
            quadratic,
            energy_offset: linear * count + quadratic * count * count,
        },
        lambda_before,
        lambda_after,
    })
}

/// Controls of the coordinate descent in [`shift_factors`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorShiftOptions {
    /// Most passes over the factors. Zero keeps the better starting point.
    pub max_sweeps: usize,
    /// A pass that lowers the objective by less than this fraction of it
    /// (of one Hartree, below one Hartree) ends the descent as converged.
    pub tolerance: f64,
}

impl Default for FactorShiftOptions {
    fn default() -> Self {
        Self {
            max_sweeps: 16,
            tolerance: 1e-10,
        }
    }
}

/// A one-body operator and factorization after [`shift_factors`].
#[derive(Debug, Clone, PartialEq)]
pub struct ShiftedFactors {
    /// `h̃ = h + (N − 1) Σ_l α_l W̃_l − μ·1`: a normal-ordered one-body
    /// operator, to be used wherever `h` was.
    pub one_body: Matrix<f64>,
    /// `W̃_l = W_l − α_l·1`, in the order supplied.
    pub vectors: Vec<Matrix<f64>>,
    /// `α_l`, one per factor.
    pub factor_shifts: Vec<f64>,
    /// `μ`, in Hartree.
    pub one_body_shift: f64,
    /// The electron number shifted for; zero when unshifted.
    pub electrons: usize,
    /// `κ = ½N(N − 1) Σ_l α_l² + μN`: add it to an eigenvalue of the shifted
    /// Hamiltonian in the `N`-electron sector, or to the core energy given to
    /// [`crate::encoding::energy_offsets`], to recover the unshifted one.
    pub energy_offset: f64,
    /// The chosen encoding's untruncated one-norm of the operators supplied.
    pub lambda_before: EncodingLambda,
    /// The same norm of the operators returned; its total is never above
    /// `lambda_before`'s.
    pub lambda_after: EncodingLambda,
    /// Passes over the factors the descent made.
    pub sweeps: usize,
    /// Whether the last pass moved the objective by less than the tolerance.
    /// Says the descent stopped, not that it reached the minimum.
    pub converged: bool,
}

/// Shift each factor by a multiple of the identity and the one-body operator
/// to match, lowering a factorized encoding's one-norm in the `N`-electron
/// sector. The module documentation gives the identity and the method.
///
/// `one_body` is the normal-ordered `h` — not the corrected `T′` — and
/// `vectors` the factorization `(pq|rs) = Σ_l W^l_pq W^l_rs`, all in one
/// orthonormal spatial-orbital basis. Under [`SymmetryShift::Off`], or when
/// no shift lowers the norm, both come back bit for bit.
///
/// Each objective evaluation is `O(n²)` for [`FactorNorm::Single`] and one
/// `n × n` eigendecomposition for [`FactorNorm::Double`]; a pass makes about
/// `66 L` of them. Sequential, so the result does not depend on the thread
/// count. Working memory is admitted against the context before allocation.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an invalid electron number or
/// descent control, or asymmetric operators; [`QError::Numeric`] for
/// mismatched shapes or non-finite values; and passes through cancellation,
/// memory refusals and a failed eigendecomposition.
pub fn shift_factors(
    ctx: &Ctx,
    shift: SymmetryShift,
    norm: FactorNorm,
    options: FactorShiftOptions,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<ShiftedFactors> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    if !options.tolerance.is_finite() || options.tolerance < 0.0 {
        return Err(QError::InvalidInput {
            field: "symmetry_shift.tolerance".into(),
            message: format!(
                "descent tolerance {} must be non-negative and finite",
                options.tolerance
            ),
        });
    }
    let symmetric = |m: &Matrix<f64>| m.all_finite() && m.is_symmetric(SYMMETRY_TOLERANCE);
    // Shape refusals are `corrected_one_body_from_vectors`'s, made first.
    let corrected = encoding::corrected_one_body_from_vectors(one_body, vectors)?;
    if n == 0 || !symmetric(one_body) || !vectors.iter().all(symmetric) {
        return Err(QError::InvalidInput {
            field: "symmetry_shift.factors".into(),
            message: "expected a finite symmetric one-body operator and finite symmetric factors"
                .into(),
        });
    }
    let bytes = (2 * vectors.len() as u64 + 8)
        .saturating_mul(n as u64)
        .saturating_mul(n as u64)
        .saturating_mul(8);
    ctx.memory().check(bytes)?;
    let _workspace = Reservation::new(ctx, bytes)?;

    let lambda_before = factor_lambda(ctx, norm, &corrected, vectors)?;
    let unshifted = |sweeps: usize, converged: bool| ShiftedFactors {
        one_body: one_body.clone(),
        vectors: vectors.to_vec(),
        factor_shifts: vec![0.0; vectors.len()],
        one_body_shift: 0.0,
        electrons: 0,
        energy_offset: 0.0,
        lambda_before,
        lambda_after: lambda_before,
        sweeps,
        converged,
    };
    let SymmetryShift::ParticleNumber { electrons } = shift else {
        return Ok(unshifted(0, true));
    };
    check_electrons(electrons, n)?;
    let count = electrons as f64;
    let descent = Descent::new(ctx, norm, count - n as f64, &corrected, vectors)?;
    let (alpha, sweeps, converged) = descent.minimise(options)?;

    // The shifted pair, then the identity part of its corrected operator.
    let mut shifted_vectors = Vec::with_capacity(vectors.len());
    let mut shifted_one = one_body.clone();
    for (a, w) in alpha.iter().zip(vectors) {
        let mut shifted = w.clone();
        for p in 0..n {
            shifted.set(p, p, w.get(p, p) - a);
        }
        if *a != 0.0 {
            shifted_one = shifted_one.axpy((count - 1.0) * a, &shifted)?;
        }
        shifted_vectors.push(shifted);
    }
    let uncentred = encoding::corrected_one_body_from_vectors(&shifted_one, &shifted_vectors)?;
    let one_body_shift = median(match norm {
        FactorNorm::Single => diagonal(&uncentred),
        FactorNorm::Double => eigh(ctx, &uncentred)?.0,
    });
    for p in 0..n {
        shifted_one.set(p, p, shifted_one.get(p, p) - one_body_shift);
    }
    let centred = encoding::corrected_one_body_from_vectors(&shifted_one, &shifted_vectors)?;
    let lambda_after = factor_lambda(ctx, norm, &centred, &shifted_vectors)?;
    let energy_offset = 0.5 * count * (count - 1.0) * alpha.iter().map(|a| a * a).sum::<f64>()
        + one_body_shift * count;
    if !energy_offset.is_finite()
        || lambda_after.total().is_nan()
        || lambda_after.total() >= lambda_before.total()
    {
        return Ok(unshifted(sweeps, converged));
    }
    Ok(ShiftedFactors {
        one_body: shifted_one,
        vectors: shifted_vectors,
        factor_shifts: alpha,
        one_body_shift,
        electrons,
        energy_offset,
        lambda_before,
        lambda_after,
        sweeps,
        converged,
    })
}

/// The convex objective of [`shift_factors`] and its coordinate descent.
struct Descent<'a> {
    ctx: &'a Ctx,
    norm: FactorNorm,
    /// `N − n`: the weight with which a factor's shift enters `T′`.
    coupling: f64,
    corrected: &'a Matrix<f64>,
    vectors: &'a [Matrix<f64>],
    /// Per factor, the points its shift is measured from: the diagonal
    /// (single) or the eigenvalues (double).
    points: Vec<Vec<f64>>,
    /// Per factor, the part of its norm a shift does not touch.
    fixed: Vec<f64>,
}

impl<'a> Descent<'a> {
    fn new(
        ctx: &'a Ctx,
        norm: FactorNorm,
        coupling: f64,
        corrected: &'a Matrix<f64>,
        vectors: &'a [Matrix<f64>],
    ) -> Result<Self> {
        let mut points = Vec::with_capacity(vectors.len());
        let mut fixed = Vec::with_capacity(vectors.len());
        for w in vectors {
            ctx.check_cancelled()?;
            match norm {
                FactorNorm::Single => {
                    let diagonal = diagonal(w);
                    let all: f64 = w.as_slice().iter().map(|v| v.abs()).sum();
                    fixed.push(all - diagonal.iter().map(|v| v.abs()).sum::<f64>());
                    points.push(diagonal);
                }
                FactorNorm::Double => {
                    points.push(eigh(ctx, w)?.0);
                    fixed.push(0.0);
                }
            }
        }
        Ok(Self {
            ctx,
            norm,
            coupling,
            corrected,
            vectors,
            points,
            fixed,
        })
    }

    /// `s_l(a) = fixed + Σ|point − a|`, the norm of factor `l` shifted by `a`.
    fn factor_norm(&self, l: usize, a: f64) -> f64 {
        self.fixed[l] + self.points[l].iter().map(|f| (f - a).abs()).sum::<f64>()
    }

    /// Factor `l`'s two-body contribution, `¼ s_l(a)²`.
    fn two_body(&self, l: usize, a: f64) -> f64 {
        let s = self.factor_norm(l, a);
        0.25 * s * s
    }

    /// The one-body norm with the identity part removed by its median.
    fn one_body(&self, m: &Matrix<f64>) -> Result<f64> {
        Ok(match self.norm {
            FactorNorm::Single => {
                let diagonal = diagonal(m);
                let all: f64 = m.as_slice().iter().map(|v| v.abs()).sum();
                all - diagonal.iter().map(|v| v.abs()).sum::<f64>() + centred_norm(&diagonal)
            }
            FactorNorm::Double => centred_norm(&eigh(self.ctx, m)?.0),
        })
    }

    /// `T′ + (N − n) Σ_l α_l W_l`.
    fn assemble(&self, alpha: &[f64]) -> Result<Matrix<f64>> {
        let mut m = self.corrected.clone();
        for (a, w) in alpha.iter().zip(self.vectors) {
            if *a != 0.0 {
                m = m.axpy(self.coupling * a, w)?;
            }
        }
        Ok(m)
    }

    fn objective(&self, alpha: &[f64]) -> Result<f64> {
        let two: f64 = alpha
            .iter()
            .enumerate()
            .map(|(l, a)| self.two_body(l, *a))
            .sum();
        Ok(self.one_body(&self.assemble(alpha)?)? + two)
    }

    /// The factor shifts, the passes made and whether the last one stalled.
    fn minimise(&self, options: FactorShiftOptions) -> Result<(Vec<f64>, usize, bool)> {
        // The better of no factor shift and the per-factor medians, which
        // minimise the two-body part alone.
        let medians: Vec<f64> = self.points.iter().map(|p| median(p.clone())).collect();
        let zeros = vec![0.0; self.vectors.len()];
        let (at_zero, at_median) = (self.objective(&zeros)?, self.objective(&medians)?);
        let (mut alpha, mut total) = if at_median <= at_zero {
            (medians, at_median)
        } else {
            (zeros, at_zero)
        };
        let mut matrix = self.assemble(&alpha)?;
        let mut sweeps = 0;
        // Without the coupling the medians are already the minimiser.
        let mut converged = self.coupling == 0.0;
        let orbitals = self.corrected.rows() as f64;
        while !converged && sweeps < options.max_sweeps {
            sweeps += 1;
            let before = total;
            for (l, w) in self.vectors.iter().enumerate() {
                self.ctx.check_cancelled()?;
                let rest = matrix.axpy(-self.coupling * alpha[l], w)?;
                let along = |a: f64| -> Result<(f64, Matrix<f64>)> {
                    let m = rest.axpy(self.coupling * a, w)?;
                    Ok((self.one_body(&m)? + self.two_body(l, a), m))
                };
                // A distance `d` outside the points' range the two-body part
                // rises at least as `½n²d` and the one-body part falls at
                // most as `|N − n|·s_l(0)`, so the minimiser is within
                // `2|N − n|·s_l(0)/n²` of that range.
                let reach =
                    2.0 * self.coupling.abs() * self.factor_norm(l, 0.0) / (orbitals * orbitals);
                let (low, high) = self.points[l]
                    .iter()
                    .chain(std::iter::once(&alpha[l]))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                        (lo.min(*v), hi.max(*v))
                    });
                let (current, _) = along(alpha[l])?;
                let (a, value, m) = golden_section(low - reach, high + reach, along)?;
                if value < current {
                    total += value - current;
                    alpha[l] = a;
                    matrix = m;
                }
            }
            converged = before - total <= options.tolerance * total.abs().max(1.0);
        }
        Ok((alpha, sweeps, converged))
    }
}

fn diagonal(m: &Matrix<f64>) -> Vec<f64> {
    (0..m.rows()).map(|p| m.get(p, p)).collect()
}

/// The untruncated one-norm of one factorized encoding, by the functions the
/// cost models read it from.
fn factor_lambda(
    ctx: &Ctx,
    norm: FactorNorm,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<EncodingLambda> {
    let lambda = match norm {
        FactorNorm::Single => encoding::lambda_single(corrected, vectors)?,
        FactorNorm::Double => {
            let factors = encoding::double_factorize(ctx, vectors, 0.0)?;
            encoding::lambda_double(ctx, corrected, &factors)?
        }
    };
    if lambda.total().is_finite() {
        Ok(lambda)
    } else {
        Err(QError::Numeric {
            operation: "symmetry shift".into(),
            message: "nonfinite factorized one-norm".into(),
        })
    }
}

fn check_electrons(electrons: usize, orbitals: usize) -> Result<()> {
    if electrons == 0 || electrons > 2 * orbitals {
        return Err(QError::InvalidInput {
            field: "symmetry_shift.electrons".into(),
            message: format!(
                "{electrons} electrons do not fit a non-empty sector of {orbitals} spatial orbitals"
            ),
        });
    }
    Ok(())
}

/// The upper middle element: a minimiser of `Σ|v − c|` over `c`.
fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// `min_c Σ|v − c|`.
fn centred_norm(values: &[f64]) -> f64 {
    let centre = median(values.to_vec());
    values.iter().map(|v| (v - centre).abs()).sum()
}

/// A minimiser of `Σ w|v − c|` over `c`: the first value, in ascending order,
/// at which the accumulated weight exceeds half the total — the upper end of
/// the interval of minimisers, as [`median`] takes.
fn weighted_median(pairs: &mut [(f64, f64)]) -> f64 {
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * pairs.iter().map(|p| p.1).sum::<f64>();
    let mut seen = 0.0;
    for (value, weight) in pairs.iter() {
        seen += weight;
        if seen > half {
            return *value;
        }
    }
    pairs.last().map_or(0.0, |p| p.0)
}

/// Golden-section search for the minimum of a unimodal function on
/// `[low, high]`, returning the best point evaluated, its value and whatever
/// the function returned beside it.
fn golden_section<T>(
    low: f64,
    high: f64,
    f: impl Fn(f64) -> Result<(f64, T)>,
) -> Result<(f64, f64, T)> {
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut a, mut b) = (low, high);
    let mut c = b - ratio * (b - a);
    let mut d = a + ratio * (b - a);
    let mut at_c = f(c)?;
    let mut at_d = f(d)?;
    for _ in 0..GOLDEN_STEPS {
        if at_c.0 < at_d.0 {
            b = d;
            d = c;
            at_d = at_c;
            c = b - ratio * (b - a);
            at_c = f(c)?;
        } else {
            a = c;
            c = d;
            at_c = at_d;
            d = a + ratio * (b - a);
            at_d = f(d)?;
        }
    }
    Ok(if at_c.0 < at_d.0 {
        (c, at_c.0, at_c.1)
    } else {
        (d, at_d.0, at_d.1)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_orbitals() -> (Matrix<f64>, Vec<f64>) {
        let h = Matrix::from_col_major(2, 2, vec![-1.25, 0.0, 0.0, -0.47]).unwrap();
        // (00|00), (11|11), (00|11) and the exchange (01|01) class.
        let mut g = vec![0.0; 16];
        let mut put =
            |p: usize, q: usize, r: usize, s: usize, v: f64| g[((p * 2 + q) * 2 + r) * 2 + s] = v;
        put(0, 0, 0, 0, 0.67);
        put(1, 1, 1, 1, 0.70);
        put(0, 0, 1, 1, 0.66);
        put(1, 1, 0, 0, 0.66);
        for (p, q, r, s) in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)] {
            put(p, q, r, s, 0.18);
        }
        (h, g)
    }

    /// The medians, by hand, on a two-orbital Hamiltonian.
    #[test]
    fn the_monomial_shift_is_the_two_medians() {
        let (h, g) = two_orbitals();
        let out = shift_integrals(
            SymmetryShift::ParticleNumber { electrons: 2 },
            CoefficientNorm::Monomial,
            &h,
            &g,
        )
        .unwrap();
        // (pp|rr) is {0.66, 0.66, 0.67, 0.70}: upper middle 0.67. The
        // diagonal of h is {-1.25, -0.47}: upper middle -0.47.
        assert!((out.shift.quadratic - 0.335).abs() < 1e-15);
        assert!((out.shift.linear - (-0.47 - 0.335)).abs() < 1e-15);
        let before = 2.0 * (1.25 + 0.47) + 2.0 * (0.67 + 0.70 + 2.0 * 0.66 + 4.0 * 0.18);
        let after = 2.0 * 0.78 + 2.0 * (0.03 + 2.0 * 0.01 + 4.0 * 0.18);
        assert!((out.lambda_before - before).abs() < 1e-13);
        assert!((out.lambda_after - after).abs() < 1e-13);
        assert!(
            (out.shift.energy_offset - (2.0 * out.shift.linear + 4.0 * out.shift.quadratic)).abs()
                < 1e-15
        );
    }

    /// `Off` is the identity, bit for bit, for every entry point.
    #[test]
    fn off_returns_the_inputs_bit_for_bit() {
        let (h, g) = two_orbitals();
        for norm in [CoefficientNorm::Monomial, CoefficientNorm::Pauli] {
            let out = shift_integrals(SymmetryShift::default(), norm, &h, &g).unwrap();
            assert_eq!(out.one_body, h);
            assert_eq!(
                out.two_body.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                g.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(out.shift, NumberShift::NONE);
            assert_eq!(out.lambda_after.to_bits(), out.lambda_before.to_bits());
        }
        assert_eq!(
            shift_integrals(SymmetryShift::Off, CoefficientNorm::Monomial, &h, &g)
                .unwrap()
                .lambda_before
                .to_bits(),
            hamiltonian::lambda(&h, &g).unwrap().total().to_bits()
        );
        let ctx = Ctx::new();
        let w = vec![Matrix::from_col_major(2, 2, vec![0.8, 0.1, 0.1, 0.6]).unwrap()];
        for norm in [FactorNorm::Single, FactorNorm::Double] {
            let out = shift_factors(
                &ctx,
                SymmetryShift::Off,
                norm,
                FactorShiftOptions::default(),
                &h,
                &w,
            )
            .unwrap();
            assert_eq!(out.one_body, h);
            assert_eq!(out.vectors, w);
            assert_eq!(out.energy_offset.to_bits(), 0.0_f64.to_bits());
            assert_eq!(out.lambda_after, out.lambda_before);
        }
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn weighted_medians_minimise_their_sums() {
        let mut pairs = vec![
            (3.0, 0.25),
            (-1.0, 0.5),
            (0.5, 0.25),
            (2.0, 0.5),
            (7.0, 0.25),
        ];
        let cost = |c: f64, pairs: &[(f64, f64)]| -> f64 {
            pairs.iter().map(|(v, w)| w * (v - c).abs()).sum()
        };
        let best = weighted_median(&mut pairs);
        for step in -40..=80 {
            let c = f64::from(step) * 0.1;
            assert!(cost(best, &pairs) <= cost(c, &pairs) + 1e-14, "{c}");
        }
        assert_eq!(median(vec![4.0, -1.0, 2.0]).to_bits(), 2.0_f64.to_bits());
        assert_eq!(median(vec![4.0, -1.0]).to_bits(), 4.0_f64.to_bits());
        assert!((centred_norm(&[4.0, -1.0, 2.0]) - 5.0).abs() < 1e-15);
    }

    #[test]
    fn golden_section_finds_a_kinked_minimum() {
        let (x, value, ()) =
            golden_section(-3.0, 5.0, |x| Ok(((x - 1.25).abs() + 0.5 * x * x, ()))).unwrap();
        // |x − 1.25| + x²/2 has its minimum at x = 1, below the kink.
        assert!((x - 1.0).abs() < 1e-7, "{x}");
        assert!((value - 0.75).abs() < 1e-13, "{value}");
    }

    #[test]
    fn invalid_inputs_are_refused() {
        let (h, g) = two_orbitals();
        let ctx = Ctx::new();
        let w = vec![Matrix::from_col_major(2, 2, vec![0.8, 0.1, 0.1, 0.6]).unwrap()];
        for electrons in [0, 5] {
            let shift = SymmetryShift::ParticleNumber { electrons };
            assert_eq!(
                shift_integrals(shift, CoefficientNorm::Monomial, &h, &g)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
            assert_eq!(
                shift_factors(
                    &ctx,
                    shift,
                    FactorNorm::Double,
                    FactorShiftOptions::default(),
                    &h,
                    &w
                )
                .unwrap_err()
                .code(),
                "INVALID_INPUT"
            );
        }
        let shift = SymmetryShift::ParticleNumber { electrons: 2 };
        let mut lopsided = g.clone();
        lopsided[1] = 0.3;
        assert_eq!(
            lambda_pauli(&h, &lopsided).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(lambda_pauli(&h, &g[1..]).unwrap_err().code(), "NUMERIC");
        let skew = vec![Matrix::from_col_major(2, 2, vec![0.8, 0.1, 0.3, 0.6]).unwrap()];
        let bad = FactorShiftOptions {
            tolerance: f64::NAN,
            ..FactorShiftOptions::default()
        };
        for (options, vectors) in [(FactorShiftOptions::default(), &skew), (bad, &w)] {
            assert_eq!(
                shift_factors(&ctx, shift, FactorNorm::Single, options, &h, vectors)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            shift_factors(
                &ctx,
                shift,
                FactorNorm::Single,
                FactorShiftOptions::default(),
                &h,
                &[Matrix::identity(3)]
            )
            .unwrap_err()
            .code(),
            "NUMERIC"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            shift_factors(
                &ctx,
                shift,
                FactorNorm::Single,
                FactorShiftOptions::default(),
                &h,
                &w
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}
