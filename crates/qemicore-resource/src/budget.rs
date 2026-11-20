//! The error budget of a *quantum* ground-state energy.
//!
//! # The problem this budget exists to fix
//!
//! A quantum ground-state energy is exact only within its active space, and in
//! practice the truncation error dwarfs the quantum phase error by orders of
//! magnitude. "1 mHa precision from QPE" on a CAS(12,10) model of an enzyme
//! cofactor quotes a rounding error against an error one to two orders larger.
//! A resource estimate published that way is not wrong so much as unanchored:
//! it answers a question about the algorithm rather than about the chemistry.
//!
//! # This budget is not the classical result's budget
//!
//! The distinction is easy to lose and worth stating twice. `CalcResult.unc`
//! describes the number this engine *computed*. The budget here describes a
//! number that would come from running QPE on the Hamiltonian this engine
//! *constructed* — a different quantity, on a machine that does not exist.
//! Merging them would produce an interval belonging to no calculation.
//!
//! # Terms that are here
//!
//! - [`qpe_precision`] — the target `ε`. A `Bound`, and trivially so: it is the
//!   knob, not an estimate of anything.
//! - [`factorization`] — the ground-state energy shift from truncating the
//!   two-electron integrals. Also a `Bound`, and the interesting one: `λ` of the
//!   *difference* between the exact and factorized integrals bounds the spectral
//!   norm of `ΔH`, and Weyl's inequality then bounds the shift in every
//!   eigenvalue, the ground state among them. That reuses the one function this
//!   crate had already, applied to a difference rather than to a Hamiltonian.
//! - [`spectral_factorization`] — an explicit second-factorization bound from
//!   reconstructed factors without an `n⁴` array, with normal-ordered one-body
//!   terms and nuclear/core constants fixed. [`encoding_errors`] adds the
//!   one-body shift needed by workflows that keep the corrected operator fixed.
//! - [`active_space`] supplies the legacy canonical-window outside-MP2 heuristic.
//!   [`correlated_active_space`] converts an explicitly supplied native selected-
//!   space correction report into a heuristic term; it does not execute a job.
//! - [`active_subspace`] bounds the lowest-eigenvalue loss of an explicit finite
//!   real symmetric matrix under coordinate restriction, with outward arithmetic.
//!   It does not assemble or bind a molecular Hamiltonian or change job defaults.
//! - [`basis_incompleteness`] is the basis-set term of a Hamiltonian built in
//!   the largest rung of a correlation-consistent ladder: a one-sided `Heuristic`
//!   from the ladder's own increments, composed through [`project_with`] only
//!   when the caller ran such a ladder with a correlated method.
//!
//! # Terms that are deliberately absent
//!
//! - **Certified molecular active-space uncertainty.** Neither the MP2 proxy nor the native
//!   correlated diagnostic is a rigorous/calibrated truncation bound. When no
//!   active term is supplied, [`Projected::missing`] names the omission; supplying
//!   a heuristic must not promote the resulting budget to a physical certificate.
//! - **Logical error.** It is defined as the QEC failure probability times
//!   the *outcome spread* — the spread of wrong answers a failed run returns.
//!   The probability is available from [`crate::qec`]; the spread is not, and
//!   multiplying by a plausible one would be inventing the term.
//! - **Basis incompleteness without a ladder.** One basis set gives nothing to
//!   extrapolate from, so [`project`] names the term as omitted, and so does
//!   every caller that builds its Hamiltonian in a single basis.
//! - **Embedding**, which belongs to the layer that owns that approximation.

use qemicore_common::schema::{
    active_correction::{ActiveCorrectionInfo, ActiveCorrectionInput},
    error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind},
};
use qemicore_common::{QError, Result};

use crate::hamiltonian::lambda;
use qemicore_tensor::dense::Matrix;

pub mod active_subspace;

/// Representation errors for the existing fixed-`T′` SF/DF cost convention.
/// Prior Cholesky/active-space errors and QPE precision must be composed by the caller.
#[derive(Debug, Clone)]
pub struct EncodingErrors {
    /// Same retained eigenvalue summary used by the DF cost model.
    pub double: crate::encoding::DoubleFactors,
    /// SF normal-ordered one-body shift relative to the supplied `h`.
    pub single_one_body: ErrorTerm,
    /// DF normal-ordered one-body shift relative to the supplied `h`.
    pub double_one_body: ErrorTerm,
    /// Replacement of original by reconstructed spectral two-body factors.
    pub second_factorization: ErrorTerm,
}

/// Bound the additional errors of the Hamiltonians actually costed with fixed `T′`.
///
/// For current factors `V`, set `A(V) = −K_V(I)/2 + J_V(I)`. The encoded
/// normal-ordered operator is `h_enc = T′ − A(V)`, not necessarily the supplied
/// `h`. Its one-body error is bounded by `2 Σ_pq |h_enc − h|_pq`, including both
/// spins. SF uses the original factors; DF also adds [`spectral_factorization`].
/// Nuclear and already-folded electronic-core constants remain fixed. A circuit
/// using a shifted operator must account for its scalar offset separately; this
/// API does not compile that circuit; [`crate::encoding::energy_offsets`]
/// separately exports its ideal amplified-operator scalar restoration.
///
/// Factors are processed one at a time. Only the eigenvalue summary is retained,
/// not all rotations or an `n⁴` tensor. Output/scratch is admitted before allocation;
/// returned summary storage is caller-owned. Arithmetic is ordinary f64, not an
/// outward-rounded enclosure. This is not an automatic threshold/error allocation.
///
/// # Errors
/// Refuses nonfinite/asymmetric/empty or mismatched matrices, invalid thresholds,
/// nonfinite arithmetic, exhausted memory and cancellation.
pub fn encoding_errors(
    ctx: &qemicore_common::ctx::Ctx,
    one_body: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    threshold: f64,
) -> Result<EncodingErrors> {
    use crate::encoding::{
        DoubleFactorized, DoubleFactors, corrected_one_body_from_vectors_with_ctx,
    };
    ctx.check_cancelled()?;
    let n = one_body.rows();
    let valid =
        |m: &Matrix<f64>| m.rows() == n && m.cols() == n && m.all_finite() && m.is_symmetric(1e-9);
    if n == 0
        || vectors.is_empty()
        || !valid(one_body)
        || !valid(corrected)
        || !threshold.is_finite()
        || threshold < 0.0
    {
        return Err(QError::InvalidInput {
            field: "budget.encoding_errors".into(),
            message: "finite symmetric operators and nonempty matching factors, with a finite nonnegative threshold, are required".into(),
        });
    }
    let bytes = (n as u64)
        .saturating_mul(n as u64)
        .saturating_mul(64)
        .saturating_add(
            (vectors.len() as u64).saturating_mul((n as u64).saturating_mul(8).saturating_add(128)),
        );
    ctx.memory().check(bytes)?;
    let _storage = qemicore_tensor::workspace::Reservation::new(ctx, bytes)?;
    for vector in vectors {
        ctx.check_cancelled()?;
        if !valid(vector) {
            return Err(QError::InvalidInput {
                field: "budget.encoding_errors".into(),
                message:
                    "factors must be finite symmetric matrices matching the one-body dimension"
                        .into(),
            });
        }
    }
    let mut single_corrected = one_body.clone();
    let mut double_corrected = one_body.clone();
    let mut double = DoubleFactors {
        rank: 0,
        eigenvectors: 0,
        eigenvalues: Vec::with_capacity(vectors.len()),
        threshold,
    };
    let mut errors = Vec::with_capacity(vectors.len());
    for w in vectors {
        ctx.check_cancelled()?;
        let original = std::slice::from_ref(w);
        let retained = DoubleFactorized::from_vectors(ctx, original, threshold)?;
        errors.push(spectral_factorization(ctx, original, &retained)?.magnitude());
        let v = retained.reconstruct_factor(ctx, 0)?;
        single_corrected =
            corrected_one_body_from_vectors_with_ctx(ctx, &single_corrected, original)?;
        double_corrected = corrected_one_body_from_vectors_with_ctx(
            ctx,
            &double_corrected,
            std::slice::from_ref(&v),
        )?;
        double.rank += retained.summary().rank;
        double.eigenvectors += retained.summary().eigenvectors;
        double
            .eigenvalues
            .push(retained.summary().eigenvalues[0].clone());
    }
    let second = qemicore_tensor::reduce::sum(&errors);
    if !second.is_finite() {
        return Err(encoding_arithmetic());
    }
    let mut second_factorization =
        ErrorTerm::symmetric(TermKind::Factorization, second, ConfidenceBasis::Bound);
    second_factorization.source = Some("second-factorization: sum of reconstructed-factor triangle/Weyl bounds with normal-ordered h and nuclear/core constants fixed; the separate one-body shift accounts for fixed T-prime; floating-point roundoff is not enclosed".into());
    Ok(EncodingErrors {
        single_one_body: fixed_corrected_shift(ctx, corrected, &single_corrected, "SF")?,
        double_one_body: fixed_corrected_shift(ctx, corrected, &double_corrected, "DF")?,
        second_factorization,
        double,
    })
}

fn fixed_corrected_shift(
    ctx: &qemicore_common::ctx::Ctx,
    used: &Matrix<f64>,
    reconstructed: &Matrix<f64>,
    encoding: &str,
) -> Result<ErrorTerm> {
    let mut deltas = Vec::with_capacity(used.as_slice().len());
    for (&a, &b) in used.as_slice().iter().zip(reconstructed.as_slice()) {
        ctx.check_cancelled()?;
        deltas.push((a - b).abs());
    }
    let bound = 2.0 * qemicore_tensor::reduce::sum(&deltas);
    if !bound.is_finite() {
        return Err(encoding_arithmetic());
    }
    let mut term = ErrorTerm::symmetric(TermKind::Factorization, bound, ConfidenceBasis::Bound);
    term.source = Some(format!(
        "{encoding} normal-ordering one-body shift: 2 sum |T-prime - (h - K(I)/2 + J(I))| in the common orthonormal spatial basis; fixed nuclear/core constants; floating-point roundoff is not enclosed"
    ));
    Ok(term)
}

fn encoding_arithmetic() -> QError {
    QError::Numeric {
        operation: "encoding error budget".into(),
        message: "nonfinite representation error".into(),
    }
}

/// Bound the energy shift from replacing supplied factors by a retained
/// spectral representation, with normal-ordered `h` and all constants fixed.
///
/// Both sets must use the same **orthonormal spatial-orbital basis** and factor
/// order. For each pair `W, V`, let `D = W − V`. Then
/// `W⊗W − V⊗V = D⊗W + V⊗D`, so the entrywise integral-difference one-norm
/// is at most `Σ_l ||D_l||₁ (||W_l||₁ + ||V_l||₁)`. Multiplying by two
/// accounts for the spin sum and Hamiltonian's half prefactor, as in
/// [`factorization`]. The triangle inequality and Weyl then bound every
/// eigenvalue shift, including in any fixed particle/spin sector.
///
/// This compares the actual reconstructed matrices, so it includes their
/// reconstruction discrepancy, not just discarded eigenvalues. It needs no
/// positive-semidefinite residual assumption and holds one `n²` reconstructed
/// factor at a time, not an `n⁴` tensor. Arithmetic is ordinary f64, not an
/// outward-rounded floating-point enclosure. The bound can be very loose.
///
/// This is only the **second-factorization** contribution. It excludes the
/// original AO/Cholesky error, basis/active-space errors and finite-register
/// errors. It does NOT apply unchanged if `T′` is held fixed while the
/// normal-ordered `h` or scalar energy shifts; those require separate terms.
/// No workflow budget is modified by calling this explicit Rust API.
///
/// # Errors
/// Refuses mismatched factor counts, nonfinite/asymmetric or wrong-sized
/// originals and nonfinite arithmetic; propagates memory and cancellation errors.
pub fn spectral_factorization(
    ctx: &qemicore_common::ctx::Ctx,
    original: &[Matrix<f64>],
    retained: &crate::encoding::DoubleFactorized<'_>,
) -> Result<ErrorTerm> {
    ctx.check_cancelled()?;
    let n = retained.orbitals();
    let invalid = || QError::InvalidInput {
        field: "budget.spectral_factorization".into(),
        message:
            "expected finite symmetric originals with matching factor count and orbital dimension"
                .into(),
    };
    if original.len() != retained.rotations().len() {
        return Err(invalid());
    }
    for w in original {
        ctx.check_cancelled()?;
        if w.rows() != n || w.cols() != n || !w.all_finite() || !w.is_symmetric(1e-9) {
            return Err(invalid());
        }
    }
    let mut bound = 0.0;
    for (index, w) in original.iter().enumerate() {
        let v = retained.reconstruct_factor(ctx, index)?;
        let (mut norm_w, mut norm_v, mut norm_delta) = (0.0, 0.0, 0.0);
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in 0..n {
                norm_w += w.get(p, q).abs();
                norm_v += v.get(p, q).abs();
                norm_delta += (w.get(p, q) - v.get(p, q)).abs();
            }
        }
        bound += 2.0 * norm_delta * (norm_w + norm_v);
        if !bound.is_finite() {
            return Err(QError::Numeric {
                operation: "budget/spectral-factorization".into(),
                message: "nonfinite factor-difference bound".into(),
            });
        }
    }
    Ok(ErrorTerm {
        source: Some("second-factorization bound: 2 Σ ||W−V||₁ (||W||₁+||V||₁) from reconstructed factors (triangle inequality/Weyl), in a common orthonormal spatial basis with normal-ordered h and nuclear/core constants fixed; excludes prior factorization, basis/active-space and finite-register errors; floating-point roundoff is not enclosed".into()),
        ..ErrorTerm::symmetric(TermKind::Factorization, bound, ConfidenceBasis::Bound)
    })
}

/// A budget for a quantum energy, with what it does not cover named.
#[derive(Debug, Clone)]
pub struct Projected {
    /// The terms that could be computed.
    pub budget: Budget,
    /// Terms a complete budget requires that this build cannot produce, and why.
    ///
    /// Carried in the value rather than left to documentation, so a consumer
    /// rendering an interval has the omissions in hand and cannot present the
    /// total as the whole story.
    pub missing: Vec<&'static str>,
}

impl Projected {
    /// Is the dominant term the one the user is paying to shrink?
    ///
    /// This is the budget made operational, and the single most useful thing the
    /// budget says: when the dominant term is not the QPE precision, buying
    /// more precision is wasted spend until the larger approximation improves.
    /// A resource estimate that cannot answer this is a figure rather than a
    /// decision.
    #[must_use]
    pub fn precision_is_dominant(&self) -> bool {
        self.budget
            .dominant()
            .is_some_and(|term| term.kind == TermKind::QpePrecision)
    }
}

/// The canonical-window outside-MP2 diagnostic as a symmetric heuristic interval.
///
/// Resource workflows evaluate a canonical window with the selected electron
/// and orbital counts, even when the selected orbitals are rotated. Its absolute
/// correlation is a cheap proxy, not the discarded correlation of that rotated
/// space, a truncation bound, or a calibrated coverage estimate. It does not
/// quantify missing static correlation or embedding error.
#[must_use]
pub fn active_space(correlation_outside: f64, electrons: usize, orbitals: usize) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(
        TermKind::ActiveSpace,
        correlation_outside.abs(),
        ConfidenceBasis::Heuristic,
    );
    term.source = Some(format!(
        "Same-sized ({electrons}, {orbitals}) canonical-window outside-MP2 heuristic: \
         {correlation_outside:.6} Ha; not a rotated-space error bound or calibrated coverage estimate"
    ));
    term
}

/// Convert an actual selected-space native correction report to a heuristic.
///
/// Its absolute signed correction includes reference-inactive excitations.
/// This is not the canonical-window MP2 proxy, a provider-error bound, a
/// calibrated interval or proof that an untrusted report came from a calculation.
/// The caller must bind the report to its actual request/provider and include
/// exactly one chosen active-space diagnostic in each applicable budget.
/// Classical SCF energies and their uncertainty are not changed by this helper.
///
/// # Errors
/// Refuses inconsistent or obsolete report metadata before emitting a term.
pub fn correlated_active_space(info: &ActiveCorrectionInfo) -> Result<ErrorTerm> {
    info.validate()?;
    let input = match info.input {
        ActiveCorrectionInput::Dense => "full dense integrals".to_string(),
        ActiveCorrectionInput::OrbitalPairFactors { count } => {
            format!("{count} actual supplied orbital-pair factors")
        }
    };
    let mut term = ErrorTerm::symmetric(
        TermKind::ActiveSpace,
        info.correction_energy_ha.abs(),
        ConfidenceBasis::Heuristic,
    );
    term.source = Some(format!(
        "Actual selected-space ({}, {}) fixed-orbital SC-NEVPT2 diagnostic from {input}: \
         {:.6} Ha, including reference-inactive excitations; heuristic only, not a \
         truncation bound or calibrated coverage estimate",
        info.alpha_electrons + info.beta_electrons,
        info.active.len(),
        info.correction_energy_ha,
    ));
    Ok(term)
}

/// The QPE precision term: the target `ε` itself.
///
/// A `Bound` because it is a *specification*. Phase estimation is run to a
/// stated precision, so the error it contributes is that precision — there is
/// nothing being approximated and nothing to calibrate.
#[must_use]
pub fn qpe_precision(epsilon: f64) -> ErrorTerm {
    ErrorTerm {
        source: Some("target phase-estimation precision".into()),
        ..ErrorTerm::symmetric(
            TermKind::QpePrecision,
            epsilon.abs(),
            ConfidenceBasis::Bound,
        )
    }
}

/// The factorization term: how far truncating the integrals moves the ground
/// state.
///
/// `exact` and `factorized` are the same `nmo⁴` two-electron array before and
/// after the rank truncation.
///
/// # Why this is a rigorous bound rather than an estimate
///
/// Write `ΔH` for the Hamiltonian built from the integral differences. Its
/// coefficient one-norm — [`lambda`], the very function this crate computes for
/// the block encoding — is an upper bound on `‖ΔH‖`, because a sum of terms with
/// unit-norm operators has spectral norm at most the sum of the coefficient
/// magnitudes. Weyl's inequality then bounds the shift of *every* eigenvalue of
/// `H` by `‖ΔH‖`, and the ground state is one of them.
///
/// So the bound is conservative in the safe direction and needs no constant from
/// any paper — which is why it can be `Bound` while this crate refuses to emit a
/// Toffoli count. It is also loose: a one-norm over `n⁴` terms is a blunt bound
/// on an operator norm, and a tighter one is a genuine research question rather
/// than an implementation detail.
///
/// # Errors
/// Returns [`QError::Numeric`] if the two arrays disagree in length, if the
/// length is not a fourth power, or if either holds a non-finite value.
pub fn factorization(exact: &[f64], factorized: &[f64], orbitals: usize) -> Result<ErrorTerm> {
    if exact.len() != factorized.len() {
        return Err(QError::Numeric {
            operation: "budget/factorization".into(),
            message: format!(
                "{} exact integrals against {} factorized ones",
                exact.len(),
                factorized.len()
            ),
        });
    }
    if exact.len() != orbitals.pow(4) {
        return Err(QError::Numeric {
            operation: "budget/factorization".into(),
            message: format!(
                "{} integrals for {orbitals} orbitals; expected {}",
                exact.len(),
                orbitals.pow(4)
            ),
        });
    }

    // Differenced in index order, so the term is a function of the inputs alone.
    let difference: Vec<f64> = exact.iter().zip(factorized).map(|(a, b)| a - b).collect();

    // The one-body block is untouched by a two-electron factorization, so the
    // difference Hamiltonian has none. Passing a zero matrix rather than
    // special-casing keeps this on the same code path `lambda` is tested on.
    let no_one_body = Matrix::<f64>::zeros(orbitals, orbitals);
    let norm = lambda(&no_one_body, &difference)?;

    Ok(ErrorTerm {
        source: Some(
            "one-norm of the integral difference, bounding ‖ΔH‖ and hence the \
             ground-state shift (Weyl)"
                .into(),
        ),
        ..ErrorTerm::symmetric(
            TermKind::Factorization,
            norm.total(),
            ConfidenceBasis::Bound,
        )
    })
}

/// The factorization term when there is no exact array to difference: a
/// bound from the factorization's own remaining diagonal.
///
/// In exact arithmetic, pivoted Cholesky leaves a residual `R` on the AO pair space that is
/// positive semi-definite with diagonal `d` — the `remaining_diagonal` the
/// decomposition stopped on — so `|R[a,b]| ≤ √(d_a d_b)`. In the orbital
/// basis the residual is `Bᵀ R B` with `B = C ⊗ C`, still positive
/// semi-definite, and two bounds on its one-norm follow, both by the same
/// Weyl argument as [`factorization`] with the array's role taken by a bound
/// on the residual:
///
/// * **From the diagonal.** `D_pq = b_pqᵀ R b_pq ≤ (Σ_μν |C_μp C_νq| √d_μν)²`,
///   and every element is at most `√(D_pq D_rs)`, so the one-norm is at most
///   `2 (Σ_μν √d_μν a_μ a_ν)²` with `a_μ = Σ_p |C_μp|`. Sharp where the
///   residual sits on a few pairs, which at convergence it does.
/// * **From the trace.** `D_pq ≤ tr(R) ‖c_p‖² ‖c_q‖²`, so the one-norm is at
///   most `2 tr(R) (Σ_p ‖c_p‖)⁴`. Sharp where the residual is spread thin.
///
/// Both formulas are rigorous under that exact PSD-residual premise, so the
/// smaller is, and the source names which held. This legacy implementation
/// uses ordinary f64 arithmetic and does not verify the premise or enclose
/// errors in factor generation or the stored/clamped residual diagonal.
/// When actual AO source values are available, use
/// [`active_subspace::determinants::transformed::factorized::residual`] to
/// enclose the actual tensor-minus-factor residual without assuming PSD.
/// A job that can hold the array gets the measured term; this is what a job
/// that cannot hold it gets instead.
#[must_use]
pub fn factorization_bound(remaining_diagonal: &[f64], coefficients: &Matrix<f64>) -> ErrorTerm {
    let nbf = coefficients.rows();
    let row_norms: Vec<f64> = (0..nbf)
        .map(|mu| {
            (0..coefficients.cols())
                .map(|p| coefficients.get(mu, p).abs())
                .sum()
        })
        .collect();
    let mut weighted = 0.0;
    for (pair, d) in remaining_diagonal.iter().enumerate() {
        if *d > 0.0 && pair < nbf * nbf {
            weighted += d.sqrt() * row_norms[pair / nbf] * row_norms[pair % nbf];
        }
    }
    let from_diagonal = 2.0 * weighted * weighted;

    let trace: f64 = remaining_diagonal.iter().map(|d| d.max(0.0)).sum();
    let mut column_norms = 0.0;
    for p in 0..coefficients.cols() {
        column_norms += coefficients
            .column(p)
            .iter()
            .map(|c| c * c)
            .sum::<f64>()
            .sqrt();
    }
    let from_trace = 2.0 * trace * column_norms.powi(4);

    let (bound, which) = if from_diagonal <= from_trace {
        (from_diagonal, "the remaining diagonal, pair by pair")
    } else {
        (
            from_trace,
            "the residual's trace and the coefficients' column norms",
        )
    };
    ErrorTerm {
        source: Some(format!(
            "bound: the factorization's residual carried into the orbital basis through {which} \
             to the one-norm of ΔH (Weyl); the exact array was never held, so the difference \
             could not be measured"
        )),
        ..ErrorTerm::symmetric(TermKind::Factorization, bound, ConfidenceBasis::Bound)
    }
}

/// How every basis omission begins, so a reader of `missing` can find it.
pub const BASIS_OMISSION_PREFIX: &str = "basis-set incompleteness";

/// What [`project`] says about the basis set: nothing was composed.
///
/// True of every caller that builds its Hamiltonian in one basis and hands
/// over no ladder, which is every caller of [`project`].
pub const BASIS_NOT_COMPOSED: &str = "basis-set incompleteness — not estimated: this Hamiltonian \
     was built in one basis set and no ladder was composed into its budget; the term is composed \
     only for an all-electron restricted job that runs a correlated correlation-consistent ladder \
     (method MP2 with a basis such as cc-pV[DT]Z)";

/// The basis-set part of a projected budget: a term, or the reason there is none.
#[derive(Debug, Clone, PartialEq)]
pub enum BasisComposition {
    /// The ladder's term, from [`basis_incompleteness`]. Boxed: a term is
    /// some four hundred bytes and the omission beside it is a pointer.
    Term(Box<ErrorTerm>),
    /// No term. The text is the omission the budget names in its place; it
    /// starts with [`BASIS_OMISSION_PREFIX`] and says why and how to get one.
    Omitted(&'static str),
}

/// The basis-incompleteness term of a Hamiltonian built in the largest rung
/// of a correlation-consistent ladder.
///
/// Phase estimation returns an eigenvalue of the Hamiltonian it is given, and
/// that Hamiltonian lives in the largest rung: nothing in it is extrapolated.
/// What separates its ground state from the complete-basis one is therefore
/// the whole remaining basis error of that rung, estimated from the ladder by
/// three magnitudes, all in Hartree:
///
/// * `reference_residual` — the last Hartree–Fock increment, standing in for
///   the reference energy's distance from its limit;
/// * `correlation_gap` — how far the largest rung's correlation energy sits
///   from its extrapolated limit. A classical result that reports the limit
///   has removed this; an encoded Hamiltonian has not;
/// * `correlation_residual` — the extrapolation's own residual, because the
///   limit the gap is measured to is itself an estimate.
///
/// They add, as two systematic truncations of one basis set pushing the same
/// way. The interval is one-sided, `plus = 0`: by the variational principle
/// the lowest eigenvalue in a finite basis lies above the complete-basis one,
/// so the truth can only be below the encoded value on this account.
///
/// A `Heuristic`. The increments are Hartree–Fock and second-order ones, used
/// as a stand-in for the basis dependence of the exact-in-basis energy; that
/// is neither a bound nor a calibrated interval, and the source says so.
///
/// # Errors
/// Returns [`QError::Numeric`] for a non-finite or negative component or a
/// non-finite sum, and [`QError::InvalidInput`] for fewer than two rungs or an
/// unnamed largest rung.
pub fn basis_incompleteness(
    reference_residual: f64,
    correlation_gap: f64,
    correlation_residual: f64,
    rungs: usize,
    largest: &str,
) -> Result<ErrorTerm> {
    if rungs < 2 || largest.trim().is_empty() {
        return Err(QError::InvalidInput {
            field: "budget.basis_incompleteness".into(),
            message: format!(
                "a ladder term needs at least two rungs and a named largest rung; got {rungs} \
                 rung(s) and {largest:?}"
            ),
        });
    }
    for (name, value) in [
        ("reference residual", reference_residual),
        ("correlation gap", correlation_gap),
        ("correlation residual", correlation_residual),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(QError::Numeric {
                operation: "budget/basis-incompleteness".into(),
                message: format!(
                    "the {name} is {value}; a finite non-negative magnitude is required"
                ),
            });
        }
    }
    let minus = reference_residual + correlation_gap + correlation_residual;
    if !minus.is_finite() {
        return Err(QError::Numeric {
            operation: "budget/basis-incompleteness".into(),
            message: "the components sum to a non-finite magnitude".into(),
        });
    }
    let mut term = ErrorTerm::asymmetric(TermKind::Basis, minus, 0.0, ConfidenceBasis::Heuristic);
    term.source = Some(format!(
        "basis-set incompleteness of the Hamiltonian built in {largest}, the largest of {rungs} \
         correlation-consistent rungs: last Hartree-Fock increment {reference_residual:.6e} Ha + \
         distance of that rung's MP2 correlation energy from its X^-3 limit {correlation_gap:.6e} \
         Ha + the extrapolation's own residual {correlation_residual:.6e} Ha; one-sided because a \
         finite-basis ground state lies above the complete-basis one; an MP2-level heuristic for \
         the exact-in-basis energy, not a bound or a calibrated interval"
    ));
    Ok(term)
}

/// How every active-space omission a budget names begins.
pub const ACTIVE_SPACE_OMISSION_PREFIX: &str = "active-space truncation";

/// What a budget says when every orbital is active.
const ACTIVE_SPACE_COMPLETE: &str = "active-space truncation — every orbital is active, so this \
     term is zero here; choose `task.active_space` and it is estimated from the MP2 correlation \
     the space leaves out, and it is usually the dominant term";

/// What a budget says for a window over a restricted open-shell reference
/// that leaves something outside it: a folded core, a discarded virtual, or
/// both.
///
/// The outside-MP2 diagnostic of [`active_space`] is a closed-shell
/// expression in canonical orbital energies. A restricted open-shell
/// reference has neither: its effective-Fock eigenvalues depend on a
/// convention, and no open-shell second-order energy is implemented. So the
/// term is absent, and absent is not zero.
pub const ACTIVE_SPACE_OPEN_SHELL: &str = "active-space truncation — not estimated: the active \
     space is a window over a restricted open-shell reference, and the outside-MP2 diagnostic is \
     defined only for a closed-shell reference with canonical orbital energies; the correlation \
     this space leaves out is unknown, not zero, and no open-shell second-order, NEVPT2 or \
     enclosed diagnostic is computed for it";

/// What a budget says for a window that is every orbital and every electron
/// of a restricted open-shell reference.
///
/// Nothing is folded and nothing is discarded, so there is no truncation to
/// estimate. That is known from the partition and was not computed, so it is
/// named rather than written as a zero-width term, and it does not carry
/// `ACTIVE_SPACE_COMPLETE`'s promise that choosing a space would be
/// estimated: for this reference it would not be.
pub const ACTIVE_SPACE_OPEN_SHELL_COMPLETE: &str = "active-space truncation — nothing is \
     truncated: the window is every orbital and every electron of the restricted open-shell \
     reference, so no correlation is left outside it and no diagnostic was computed; a smaller \
     window over this reference would have no estimate, because the outside-MP2 diagnostic is \
     defined only for a closed-shell reference with canonical orbital energies";

/// The omission an open-shell window names: [`ACTIVE_SPACE_OPEN_SHELL`], or
/// [`ACTIVE_SPACE_OPEN_SHELL_COMPLETE`] when `complete` says nothing is
/// folded and no orbital is left out.
#[must_use]
pub const fn open_shell_omission(complete: bool) -> &'static str {
    if complete {
        ACTIVE_SPACE_OPEN_SHELL_COMPLETE
    } else {
        ACTIVE_SPACE_OPEN_SHELL
    }
}

/// The open-shell omission a recorded text is, or `None` for any other text:
/// what lets a stored reason be composed again without trusting its wording.
#[must_use]
pub fn recorded_open_shell_omission(text: &str) -> Option<&'static str> {
    [ACTIVE_SPACE_OPEN_SHELL, ACTIVE_SPACE_OPEN_SHELL_COMPLETE]
        .into_iter()
        .find(|known| *known == text)
}

/// The active-space part of a projected budget: nothing truncated, a term, or
/// the reason a truncated space has none.
#[derive(Debug, Clone, PartialEq)]
pub enum ActiveSpaceComposition {
    /// Every orbital is active. No term; the budget says it is zero.
    Complete,
    /// The truncated space's diagnostic term. Boxed for the reason
    /// [`BasisComposition::Term`] is.
    Term(Box<ErrorTerm>),
    /// A truncated space with no diagnostic. No term, and never a zero one:
    /// the text is the omission the budget names in its place, and it starts
    /// with [`ACTIVE_SPACE_OMISSION_PREFIX`].
    Omitted(&'static str),
}

impl From<Option<ErrorTerm>> for ActiveSpaceComposition {
    /// The two cases [`project`] has always had: a term, or the full space.
    fn from(term: Option<ErrorTerm>) -> Self {
        term.map_or(Self::Complete, |term| Self::Term(Box::new(term)))
    }
}

/// Assemble the budget for a QPE run at precision `epsilon`.
///
/// `factorization_error` is the term from [`factorization`] when the
/// Hamiltonian was factorized, and `None` when the exact integrals are being
/// block-encoded. No basis term is composed: the budget names
/// [`BASIS_NOT_COMPOSED`]. Use [`project_with`] to compose one.
#[must_use]
pub fn project(
    epsilon: f64,
    factorization_error: Option<ErrorTerm>,
    active_space_error: Option<ErrorTerm>,
) -> Projected {
    assemble(
        epsilon,
        factorization_error,
        active_space_error.into(),
        BasisComposition::Omitted(BASIS_NOT_COMPOSED),
    )
}

/// [`project`], with the basis-set part stated by the caller: the ladder's
/// term, pushed after the others, or the omission to name in its place.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a term that is not a finite,
/// non-negative [`TermKind::Basis`] interval, and for an omission that does
/// not start with [`BASIS_OMISSION_PREFIX`].
pub fn project_with(
    epsilon: f64,
    factorization_error: Option<ErrorTerm>,
    active_space_error: Option<ErrorTerm>,
    basis: BasisComposition,
) -> Result<Projected> {
    validate_basis(&basis)?;
    Ok(assemble(
        epsilon,
        factorization_error,
        active_space_error.into(),
        basis,
    ))
}

fn validate_basis(basis: &BasisComposition) -> Result<()> {
    let valid = match basis {
        BasisComposition::Term(term) => {
            term.kind == TermKind::Basis
                && term.minus.is_finite()
                && term.plus.is_finite()
                && term.minus >= 0.0
                && term.plus >= 0.0
        }
        BasisComposition::Omitted(text) => text.starts_with(BASIS_OMISSION_PREFIX),
    };
    if !valid {
        return Err(QError::InvalidInput {
            field: "budget.basis".into(),
            message: "expected a finite non-negative basis term, or an omission that names \
                      basis-set incompleteness"
                .into(),
        });
    }
    Ok(())
}

/// [`project_with`], with the active-space part stated by the caller as well:
/// a truncated space that has no diagnostic names why, where [`project_with`]
/// given no term would say that every orbital is active.
///
/// # Errors
/// As [`project_with`], and [`QError::InvalidInput`] for an active-space term
/// that is not a finite, non-negative [`TermKind::ActiveSpace`] interval or
/// an omission that does not start with [`ACTIVE_SPACE_OMISSION_PREFIX`].
pub fn project_stated(
    epsilon: f64,
    factorization_error: Option<ErrorTerm>,
    active_space: ActiveSpaceComposition,
    basis: BasisComposition,
) -> Result<Projected> {
    let valid = match &active_space {
        ActiveSpaceComposition::Complete => true,
        ActiveSpaceComposition::Term(term) => {
            term.kind == TermKind::ActiveSpace
                && term.minus.is_finite()
                && term.plus.is_finite()
                && term.minus >= 0.0
                && term.plus >= 0.0
        }
        ActiveSpaceComposition::Omitted(text) => text.starts_with(ACTIVE_SPACE_OMISSION_PREFIX),
    };
    if !valid {
        return Err(QError::InvalidInput {
            field: "budget.active_space".into(),
            message: "expected a finite non-negative active-space term, or an omission that \
                      names active-space truncation"
                .into(),
        });
    }
    validate_basis(&basis)?;
    Ok(assemble(epsilon, factorization_error, active_space, basis))
}

fn assemble(
    epsilon: f64,
    factorization_error: Option<ErrorTerm>,
    active_space: ActiveSpaceComposition,
    basis: BasisComposition,
) -> Projected {
    let mut budget = Budget::new();
    budget.push(qpe_precision(epsilon));
    let factorized = factorization_error.is_some();
    if let Some(term) = factorization_error {
        budget.push(term);
    }
    let mut missing = Vec::new();
    match active_space {
        ActiveSpaceComposition::Term(term) => budget.push(*term),
        ActiveSpaceComposition::Complete => missing.push(ACTIVE_SPACE_COMPLETE),
        ActiveSpaceComposition::Omitted(text) => missing.push(text),
    }
    missing.push(
        "logical error — needs the spread of outcomes a failed QEC run returns, \
         which this build cannot estimate; the failure probability alone is not \
         an energy",
    );
    match basis {
        BasisComposition::Term(term) => budget.push(*term),
        BasisComposition::Omitted(text) => missing.push(text),
    }
    if !factorized {
        missing.push(
            "factorization rank — no factorization was applied, so the exact \
             integrals are being encoded and this term is genuinely zero rather \
             than merely absent",
        );
    }
    Projected { budget, missing }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_bound_is_zero_for_identity_and_scales_quadratically() {
        use crate::encoding::DoubleFactorized;
        use qemicore_common::ctx::Ctx;
        let ctx = Ctx::new();
        let mut w = Matrix::identity(2);
        w.set(1, 1, -0.25);
        let original = [w];
        let full = DoubleFactorized::from_vectors(&ctx, &original, 0.0).unwrap();
        assert_eq!(
            spectral_factorization(&ctx, &original, &full)
                .unwrap()
                .magnitude()
                .to_bits(),
            0.0_f64.to_bits()
        );
        let truncated = DoubleFactorized::from_vectors(&ctx, &original, 0.4).unwrap();
        let bound = spectral_factorization(&ctx, &original, &truncated)
            .unwrap()
            .magnitude();
        // D has entry norm .25, W has 1.25, V has 1: 2 * .25 * 2.25.
        assert!((bound - 1.125).abs() < 1e-14);
        let scaled = [original[0].axpy(1.0, &original[0]).unwrap()];
        let scaled_factors = DoubleFactorized::from_vectors(&ctx, &scaled, 1.6).unwrap();
        assert!(
            (spectral_factorization(&ctx, &scaled, &scaled_factors)
                .unwrap()
                .magnitude()
                - 4.0 * bound)
                .abs()
                < 1e-14
        );
    }

    #[test]
    fn spectral_bound_enforces_shape_memory_cancellation_and_finiteness() {
        use crate::encoding::DoubleFactorized;
        use qemicore_common::ctx::Ctx;
        let ctx = Ctx::new();
        let original = [Matrix::identity(2)];
        let retained = DoubleFactorized::from_vectors(&ctx, &original, 0.0).unwrap();
        let mut bad = Matrix::identity(2);
        bad.set(0, 1, 1.0);
        let mut nonfinite = Matrix::identity(2);
        nonfinite.set(0, 0, f64::NAN);
        for input in [
            vec![],
            vec![Matrix::identity(3)],
            vec![bad],
            vec![nonfinite],
        ] {
            assert_eq!(
                spectral_factorization(&ctx, &input, &retained)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut huge = Matrix::identity(2);
        huge.set(0, 0, f64::MAX);
        assert_eq!(
            spectral_factorization(&ctx, &[huge], &retained)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            spectral_factorization(&tiny, &original, &retained)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            spectral_factorization(&ctx, &original, &retained)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn spectral_bound_and_energy_fit_without_a_four_index_tensor() {
        use crate::{encoding::DoubleFactorized, hamiltonian::SpectralHamiltonian};
        use qemicore_common::ctx::Ctx;
        let ctx = Ctx::new().with_memory_limit(1 << 20);
        let n: usize = 40;
        assert!((n.pow(4) * 8) as u64 > ctx.memory().limit());
        let mut w = Matrix::zeros(n, n);
        w.set(0, 0, 0.5);
        w.set(1, 1, -0.125);
        let original = [w];
        let retained = DoubleFactorized::from_vectors(&ctx, &original, 0.1).unwrap();
        let bound = spectral_factorization(&ctx, &original, &retained).unwrap();
        assert!((bound.magnitude() - 0.28125).abs() < 1e-14);
        let h = Matrix::identity(n);
        let view = SpectralHamiltonian::new(&ctx, &h, &retained, 0.7, -1.2).unwrap();
        let mut density = Matrix::zeros(n, n);
        density.set(0, 0, 2.0);
        assert!((view.mean_field_energy(&ctx, &density).unwrap() - 1.75).abs() < 1e-13);
        assert_eq!(ctx.memory().used(), 0); // These small arrays are below the reservation threshold.
    }

    /// The precision term is the precision. Nothing subtler.
    #[test]
    fn the_precision_term_is_the_requested_precision() {
        let term = qpe_precision(1.6e-3);
        assert_eq!(term.kind, TermKind::QpePrecision);
        assert!((term.magnitude() - 1.6e-3).abs() < 1e-18);
        assert_eq!(term.basis, ConfidenceBasis::Bound);
    }

    /// An untruncated factorization contributes exactly nothing.
    ///
    /// The boundary that keeps the term honest: identical arrays must give
    /// zero, not a small positive number from summing magnitudes of rounding.
    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exactly zero is the assertion: a tolerance would pass on a term that summed rounding"
    )]
    fn an_exact_factorization_contributes_zero() {
        let exact: Vec<f64> = (0..16).map(|i| 0.1 * f64::from(i)).collect();
        let term = factorization(&exact, &exact, 2).expect("term");
        assert_eq!(term.magnitude(), 0.0);
    }

    /// The term is a **one-norm of the difference**, so errors of opposite sign
    /// add rather than cancel.
    ///
    /// This is the mistake that would flatter the answer: differencing and then
    /// summing signed would give a much smaller number for a realistic
    /// truncation, and therefore a much tighter — and wrong — bound.
    #[test]
    fn opposite_errors_add_rather_than_cancel() {
        let exact = vec![0.0; 16];
        let mut factorized = vec![0.0; 16];
        factorized[0] = 0.5;
        factorized[1] = -0.5;
        let term = factorization(&exact, &factorized, 2).expect("term");
        // 2 * (0.5 + 0.5), the spin factor λ applies.
        assert!(
            (term.magnitude() - 2.0).abs() < 1e-15,
            "signed differencing would give 0; got {}",
            term.magnitude()
        );
    }

    /// The bound really does bound: it is at least the largest single error.
    ///
    /// A necessary condition rather than the full claim, but it is the one that
    /// fails if the term were ever computed as a mean or an RMS — both of which
    /// look plausible and neither of which bounds anything.
    #[test]
    fn the_bound_is_not_an_average() {
        let exact = vec![0.0; 81];
        let mut factorized = vec![0.0; 81];
        factorized[40] = 0.25;
        let term = factorization(&exact, &factorized, 3).expect("term");
        assert!(
            term.magnitude() >= 0.25,
            "a bound cannot be smaller than one of the errors it bounds: {}",
            term.magnitude()
        );
    }

    /// Mismatched inputs are refused rather than zipped to the shorter one.
    ///
    /// `zip` stops at the shorter iterator, so a length mismatch would silently
    /// ignore the tail and report a *smaller* error — the failure that flatters.
    #[test]
    fn mismatched_arrays_are_refused() {
        assert_eq!(
            factorization(&[0.0; 16], &[0.0; 15], 2)
                .expect_err("must refuse")
                .code(),
            "NUMERIC"
        );
        assert_eq!(
            factorization(&[0.0; 15], &[0.0; 15], 2)
                .expect_err("not a fourth power")
                .code(),
            "NUMERIC"
        );
    }

    /// **Every budget names what it does not cover.**
    ///
    /// The most important test here. A budget missing the active-space
    /// term is missing what is usually its largest contribution, and an interval
    /// presented without that caveat reads as the whole uncertainty. Listing the
    /// omissions in the value rather than in documentation is what stops a
    /// renderer from presenting a partial budget as a complete one.
    #[test]
    fn the_budget_names_its_missing_terms() {
        let projected = project(1.6e-3, None, None);
        assert!(
            projected.missing.iter().any(|m| m.contains("active-space")),
            "{:?}",
            projected.missing
        );
        assert!(
            projected
                .missing
                .iter()
                .any(|m| m.contains("usually the dominant term")),
            "the omission must say how much it matters"
        );
        assert!(
            projected
                .missing
                .iter()
                .any(|m| m.contains("logical error"))
        );
    }

    /// With no factorization, that term is reported as *zero*, not as absent.
    ///
    /// Two different statements. "We did not factorize" means the term is
    /// genuinely zero; "we cannot compute it" means the budget is incomplete.
    /// Collapsing them would make an exact encoding look like a gap.
    #[test]
    fn an_unfactorized_estimate_says_the_term_is_zero_not_unknown() {
        let projected = project(1e-3, None, None);
        assert!(
            projected
                .missing
                .iter()
                .any(|m| m.contains("genuinely zero rather")),
            "{:?}",
            projected.missing
        );
    }

    /// **The dominance question, which is what a budget is for.**
    ///
    /// When factorization error dwarfs the requested precision, buying more
    /// precision is wasted spend. That single flag is the difference between a
    /// resource estimate and a decision.
    #[test]
    fn dominance_says_whether_more_precision_would_help() {
        let tight = project(1e-6, None, None);
        assert!(
            tight.precision_is_dominant(),
            "with no other term, precision must dominate"
        );

        let mut factorized = vec![0.0; 16];
        factorized[0] = 1.0; // a 2.0 Ha bound, vastly above any precision
        let coarse = project(
            1e-6,
            Some(factorization(&[0.0; 16], &factorized, 2).expect("term")),
            None,
        );
        assert!(
            !coarse.precision_is_dominant(),
            "a factorization error above the precision must dominate it"
        );
        assert_eq!(
            coarse.budget.dominant().map(|t| t.kind),
            Some(TermKind::Factorization)
        );
    }

    /// The ladder term is the sum of its three magnitudes, on one side only.
    ///
    /// Dyadic inputs, so the sum is exact and the comparison is bit for bit.
    #[test]
    fn the_basis_term_is_the_sum_of_its_components_on_the_lower_side() {
        let term = basis_incompleteness(0.5, 0.25, 0.125, 2, "cc-pVTZ").expect("term");
        assert_eq!(term.kind, TermKind::Basis);
        assert_eq!(term.basis, ConfidenceBasis::Heuristic);
        assert_eq!(term.minus.to_bits(), 0.875_f64.to_bits());
        assert_eq!(term.plus.to_bits(), 0.0_f64.to_bits());
        assert_eq!(term.coverage, None);
        let source = term.source.as_deref().expect("source");
        for said in ["cc-pVTZ", "largest of 2", "one-sided", "not a bound"] {
            assert!(source.contains(said), "{source}");
        }
        // A converged ladder contributes exactly nothing rather than rounding.
        let converged = basis_incompleteness(0.0, 0.0, 0.0, 3, "cc-pVQZ").expect("term");
        assert_eq!(converged.magnitude().to_bits(), 0.0_f64.to_bits());
    }

    /// A component that is not a magnitude is refused, not folded in by `abs`.
    ///
    /// `ErrorTerm::asymmetric` takes absolute values, so a negative residual
    /// handed straight to it would become a plausible positive width.
    #[test]
    fn a_basis_component_that_is_not_a_magnitude_is_refused() {
        for bad in [-1e-6, f64::NAN, f64::INFINITY] {
            for slot in 0..3 {
                let mut parts = [1e-3, 2e-3, 3e-3];
                parts[slot] = bad;
                assert_eq!(
                    basis_incompleteness(parts[0], parts[1], parts[2], 2, "cc-pVTZ")
                        .expect_err("refused")
                        .code(),
                    "NUMERIC",
                    "{bad} in slot {slot}"
                );
            }
        }
        assert_eq!(
            basis_incompleteness(f64::MAX, f64::MAX, 0.0, 2, "cc-pVTZ")
                .expect_err("overflow")
                .code(),
            "NUMERIC"
        );
        for (rungs, largest) in [(1, "cc-pVTZ"), (0, "cc-pVTZ"), (2, " ")] {
            assert_eq!(
                basis_incompleteness(1e-3, 1e-3, 1e-3, rungs, largest)
                    .expect_err("refused")
                    .code(),
                "INVALID_INPUT"
            );
        }
    }

    /// A composed term replaces the omission; it does not sit beside it.
    #[test]
    fn a_composed_basis_term_replaces_the_omission() {
        let named = |p: &Projected| {
            p.missing
                .iter()
                .filter(|m| m.starts_with(BASIS_OMISSION_PREFIX))
                .count()
        };
        let plain = project(1e-3, None, None);
        assert_eq!(named(&plain), 1);
        assert!(plain.missing.contains(&BASIS_NOT_COMPOSED));
        assert!(plain.budget.terms.iter().all(|t| t.kind != TermKind::Basis));

        let term = basis_incompleteness(4e-3, 2e-3, 2e-3, 2, "cc-pVTZ").expect("term");
        let composed = project_with(
            1e-3,
            None,
            None,
            BasisComposition::Term(Box::new(term.clone())),
        )
        .expect("budget");
        assert_eq!(named(&composed), 0);
        assert_eq!(composed.budget.terms.last(), Some(&term));
        assert_eq!(
            composed
                .budget
                .terms
                .iter()
                .filter(|t| t.kind == TermKind::Basis)
                .count(),
            1
        );
        // Everything else the budget names is what `project` names.
        let rest = |p: &Projected| -> Vec<&'static str> {
            p.missing
                .iter()
                .copied()
                .filter(|m| !m.starts_with(BASIS_OMISSION_PREFIX))
                .collect()
        };
        assert_eq!(rest(&composed), rest(&plain));
        // 8 mHa of basis error against 1 mHa of precision: more precision is
        // not what this estimate needs.
        assert!(!composed.precision_is_dominant());
        assert_eq!(
            composed.budget.dominant().map(|t| t.kind),
            Some(TermKind::Basis)
        );

        let why: &'static str = "basis-set incompleteness — a caller's own reason";
        let omitted =
            project_with(1e-3, None, None, BasisComposition::Omitted(why)).expect("budget");
        assert_eq!(named(&omitted), 1);
        assert!(omitted.missing.contains(&why));
        assert_eq!(omitted.budget, plain.budget);
    }

    /// The composition refuses a term of another kind and an unnamed omission.
    #[test]
    fn a_basis_composition_that_is_not_one_is_refused() {
        let mut negative = basis_incompleteness(1e-3, 0.0, 0.0, 2, "cc-pVTZ").expect("term");
        negative.minus = -1e-3;
        let mut nonfinite = negative.clone();
        nonfinite.minus = f64::NAN;
        for bad in [
            BasisComposition::Term(Box::new(qpe_precision(1e-3))),
            BasisComposition::Term(Box::new(negative)),
            BasisComposition::Term(Box::new(nonfinite)),
            BasisComposition::Omitted("logical error, mislabelled"),
        ] {
            assert_eq!(
                project_with(1e-3, None, None, bad)
                    .expect_err("refused")
                    .code(),
                "INVALID_INPUT"
            );
        }
    }

    /// **A truncated space with no diagnostic names why, and is never called
    /// complete or given a zero term.** Stating `Complete` or a term is
    /// exactly what [`project_with`] has always assembled.
    #[test]
    fn a_stated_active_space_omission_replaces_the_full_space_wording() {
        let basis = || BasisComposition::Omitted(BASIS_NOT_COMPOSED);
        let named = |p: &Projected| -> Vec<&'static str> {
            p.missing
                .iter()
                .copied()
                .filter(|m| m.starts_with(ACTIVE_SPACE_OMISSION_PREFIX))
                .collect()
        };
        let full = project(1e-3, None, None);
        assert_eq!(named(&full).len(), 1);
        assert!(named(&full)[0].contains("every orbital is active"));
        let complete = project_stated(1e-3, None, ActiveSpaceComposition::Complete, basis())
            .expect("complete");
        assert_eq!(complete.budget, full.budget);
        assert_eq!(complete.missing, full.missing);

        let term = active_space(-2e-2, 2, 4);
        let truncated = project(1e-3, None, Some(term.clone()));
        let stated = project_stated(
            1e-3,
            None,
            ActiveSpaceComposition::Term(Box::new(term)),
            basis(),
        )
        .expect("term");
        assert_eq!(stated.budget, truncated.budget);
        assert_eq!(stated.missing, truncated.missing);
        assert!(named(&truncated).is_empty());

        let open = project_stated(
            1e-3,
            None,
            ActiveSpaceComposition::Omitted(ACTIVE_SPACE_OPEN_SHELL),
            basis(),
        )
        .expect("omitted");
        assert_eq!(named(&open), vec![ACTIVE_SPACE_OPEN_SHELL]);
        assert!(!ACTIVE_SPACE_OPEN_SHELL.contains("every orbital is active"));
        for said in ["not estimated", "not zero", "open-shell"] {
            assert!(ACTIVE_SPACE_OPEN_SHELL.contains(said), "{said}");
        }
        // No term stands in for the omission: the budget is the full-space
        // one, and only what it names differs.
        assert_eq!(open.budget, full.budget);
        assert!(
            open.budget
                .terms
                .iter()
                .all(|t| t.kind != TermKind::ActiveSpace)
        );
        let rest = |p: &Projected| -> Vec<&'static str> {
            p.missing
                .iter()
                .copied()
                .filter(|m| !m.starts_with(ACTIVE_SPACE_OMISSION_PREFIX))
                .collect()
        };
        assert_eq!(rest(&open), rest(&full));

        // A window of everything truncates nothing, and says that instead of
        // "unknown": still no term, still not the full-space wording, which
        // promises an estimate this reference would not get.
        let whole = project_stated(
            1e-3,
            None,
            ActiveSpaceComposition::Omitted(ACTIVE_SPACE_OPEN_SHELL_COMPLETE),
            basis(),
        )
        .expect("omitted");
        assert_eq!(named(&whole), vec![ACTIVE_SPACE_OPEN_SHELL_COMPLETE]);
        assert_eq!(whole.budget, full.budget);
        assert_eq!(rest(&whole), rest(&full));
        for unsaid in ["unknown", "every orbital is active", "it is estimated"] {
            assert!(
                !ACTIVE_SPACE_OPEN_SHELL_COMPLETE.contains(unsaid),
                "{unsaid}"
            );
        }
        for said in ["nothing is truncated", "no diagnostic was computed"] {
            assert!(ACTIVE_SPACE_OPEN_SHELL_COMPLETE.contains(said), "{said}");
        }
        assert_eq!(open_shell_omission(false), ACTIVE_SPACE_OPEN_SHELL);
        assert_eq!(open_shell_omission(true), ACTIVE_SPACE_OPEN_SHELL_COMPLETE);
        for known in [ACTIVE_SPACE_OPEN_SHELL, ACTIVE_SPACE_OPEN_SHELL_COMPLETE] {
            assert_eq!(recorded_open_shell_omission(known), Some(known));
        }
        for other in ["", "active-space truncation — zero", ACTIVE_SPACE_COMPLETE] {
            assert_eq!(recorded_open_shell_omission(other), None, "{other}");
        }
    }

    /// The stated composition refuses a term of another kind, a width that is
    /// not a magnitude, and an omission that does not name the truncation.
    #[test]
    fn an_active_space_composition_that_is_not_one_is_refused() {
        let mut negative = active_space(-1e-2, 2, 4);
        negative.minus = -1e-2;
        let mut nonfinite = active_space(-1e-2, 2, 4);
        nonfinite.plus = f64::NAN;
        for bad in [
            ActiveSpaceComposition::Term(Box::new(qpe_precision(1e-3))),
            ActiveSpaceComposition::Term(Box::new(negative)),
            ActiveSpaceComposition::Term(Box::new(nonfinite)),
            ActiveSpaceComposition::Omitted("basis-set incompleteness, mislabelled"),
        ] {
            assert_eq!(
                project_stated(
                    1e-3,
                    None,
                    bad,
                    BasisComposition::Omitted(BASIS_NOT_COMPOSED)
                )
                .expect_err("refused")
                .code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            project_stated(
                1e-3,
                None,
                ActiveSpaceComposition::Complete,
                BasisComposition::Omitted("logical error, mislabelled")
            )
            .expect_err("refused")
            .code(),
            "INVALID_INPUT"
        );
    }
}

#[cfg(test)]
mod bound_tests {
    use super::*;

    /// The bound is at least the measured term for a residual it describes,
    /// and scales with the trace.
    ///
    /// A uniform residual `1e-3` on every pair is the rank-one, positive
    /// semi-definite matrix `1e-3 · 𝟙𝟙ᵀ`, whose trace over four pairs is
    /// `4e-3`; an orthogonal rotation of the orbitals leaves the Euclidean
    /// column norms at one, so the bound is `2 · 4e-3 · 2⁴` against the
    /// measured `2 · 16 · 1e-3`.
    #[test]
    fn the_bound_covers_the_measured_term() {
        let n = 2;
        let mut coefficients = Matrix::zeros(n, n);
        coefficients.set(0, 0, 0.8);
        coefficients.set(1, 0, 0.6);
        coefficients.set(0, 1, -0.6);
        coefficients.set(1, 1, 0.8);
        let exact = vec![0.5; n.pow(4)];
        let factorized: Vec<f64> = exact.iter().map(|v| v - 1e-3).collect();
        let measured = factorization(&exact, &factorized, n).expect("term");
        let diagonal = vec![1e-3; n * n];
        let bound = factorization_bound(&diagonal, &coefficients);
        assert!(
            bound.plus >= measured.plus,
            "{} < {}",
            bound.plus,
            measured.plus
        );
        // The trace bound is 2 · 4e-3 · 2⁴ = 0.128; the diagonal bound is
        // 2 (4 · √1e-3 · 1.4²)² = 0.123, and the smaller is taken.
        assert!(bound.plus <= 2.0 * 4e-3 * 16.0 + 1e-15, "{}", bound.plus);
        assert_eq!(bound.basis, ConfidenceBasis::Bound);
        assert_eq!(bound.kind, TermKind::Factorization);
        let tighter = factorization_bound(&vec![1e-6; n * n], &coefficients);
        assert!((tighter.plus * 1e3 - bound.plus).abs() < 1e-12 * bound.plus);
        assert!(
            bound
                .source
                .as_deref()
                .is_some_and(|s| s.contains("never held"))
        );
        // A residual on one pair alone: the diagonal bound sees one pair, the
        // trace bound cannot, and the smaller wins by a wide margin.
        let mut lone = vec![0.0; n * n];
        lone[3] = 1e-3;
        let sharp = factorization_bound(&lone, &coefficients);
        assert!(
            sharp.plus < bound.plus / 4.0,
            "{} vs {}",
            sharp.plus,
            bound.plus
        );
    }
}
