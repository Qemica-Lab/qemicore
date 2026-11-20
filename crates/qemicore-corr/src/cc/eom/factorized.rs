//! Singlet EOM-EE-CCSD excitation energies from three-index factors: no
//! `nbf⁴` array, no `v⁴` block, no spin-orbital storage.
//!
//! The dense module ([`super::run`]) builds the transformed Hamiltonian over
//! spin orbitals from the dense integrals, which is what stops it at
//! [`super::MAX_CORRELATED_ORBITALS`]. Here the integrals arrive as factors,
//! `(μν|λσ) ≈ Σ_Q B^Q_μν B^Q_λσ`, from a pivoted Cholesky decomposition or
//! from density fitting ([`crate::cc::factorized`]), and the product `H̄R`
//! is evaluated in the closed-shell coordinates of the singlet sector
//! without any array beyond those factorised CCSD already holds.
//!
//! # The product, and why it is exact
//!
//! For a singlet `R` in the coordinates of closed-shell coupled cluster
//! itself — `r_i^a` and the opposite-spin `r_ij^ab = r_ji^ba` — the product
//! the eigenvalue problem needs is the derivative of the amplitude equations
//! along `R`. With `Ω_μ(T) = ⟨μ|e^{−T} H e^{T}|Φ⟩` the residual of the CCSD
//! equations, and `R` commuting with `T`,
//!
//! ```text
//! ⟨μ|[H̄, R]|Φ⟩ = d/dε Ω_μ(T + εR) |_{ε=0}
//! ```
//!
//! (Stanton and Bartlett's EOM matrix is the Jacobian of the amplitude
//! equations.) `Ω` is a polynomial of degree four in the amplitudes —
//! quadratic in `T₂`, quartic in `T₁` — so along a line it is a quartic in
//! `ε`, and the five-point central difference
//!
//! ```text
//! Ω′(0) = [8(Ω(h) − Ω(−h)) − (Ω(2h) − Ω(−2h))] / 12h
//! ```
//!
//! is exact for it: no truncation error at any step `h`, only rounding,
//! which the step [`STENCIL_STEP`] (relative to `‖R‖`) keeps near the
//! rounding of one residual evaluation. The residual evaluated is the one
//! factorised CCSD solves — the same function, its particle ladder and its
//! `(ia|bc)` terms contracted from the factors — so this module contains no
//! second transcription of the equations. The reference weight
//! `r₀ = ⟨Φ|[H̄, R]|Φ⟩ / ω` is the derivative of the CCSD energy functional,
//! a quadratic, by the three-point difference, exact for the same reason.
//!
//! The price is time: one product costs four residual evaluations — four
//! factorised CCSD iterations without their DIIS step — where a
//! hand-linearised product costs about one and a half. That is the trade
//! made here for equations that cannot drift from the ones the ground state
//! was converged with.
//!
//! # The solver
//!
//! The dense module's, unchanged: guesses from configuration interaction
//! singles (from the stored `(ia|jb)` and `(ij|ab)` blocks), completed by
//! unit doubles; the orbital-energy preconditioner; the non-symmetric
//! Davidson iteration with its convergence controls and subspace ceiling;
//! the same normalisation, phase, singles weight and budget per state.
//!
//! # What is here, and what is not
//!
//! Singlet excitation energies, eigenvectors and reference weights of a
//! closed-shell ground state. Triplets are refused: a triplet `R` leaves
//! the closed-shell parametrisation the residual is written in, so the
//! derivative above does not give its product. Transition properties are
//! not computed: they need the left eigenvectors and the Λ equations, whose
//! products are the transposed Jacobian, and no left-hand product is
//! evaluated here. Both remain with the dense module.
//!
//! # What is stored
//!
//! Factorised CCSD's blocks and factors — nothing with three or four
//! virtual indices: the residual's `(ia|bc)` terms are contracted from the
//! factors, as its particle ladder is, so the largest arrays are of the
//! amplitudes' size, `o²v²` — plus the Davidson subspace (five vectors of
//! `o·v + o²v²` per subspace vector, as in the dense module) and the CIS
//! matrix `(ov)²` while the guesses are made. The ceiling is the factorised
//! one, [`crate::cc::factorized::MAX_WORKSPACE_BYTES`], against
//! [`workspace_bytes`]; there is no orbital ceiling.
//!
//! # The error the factors carry
//!
//! With factors that reproduce the integrals to rounding this is the dense
//! module's calculation, root for root. With coarser factors it is EOM-CCSD
//! of the Hamiltonian the factors describe, and each state's budget carries
//! a factorisation term labelled heuristic — nothing the factors carry
//! bounds an eigenvalue of `H̄`. For Cholesky factors it is factorised
//! CCSD's scale, applied to the excitation energy: on water in cc-pVDZ the
//! excitation-energy errors at thresholds `1e-3` to `1e-6` lie 4 to 22 times
//! below it. For a fit it is [`FIT_ERROR_PER_ATOM`], three times RI-MP2's
//! per-atom figure, because a correlation-fitting set was measured to miss
//! excitation energies by more than RI-MP2's figure allows.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::ErrorTerm;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::{
    AMPLITUDE_RESIDUAL_TOLERANCE, EomResult, EomSettings, Roots, Spin, check_amplitudes,
    check_settings, cis_with, fock_matrix, guesses, invalid, plans, solve_with, states,
};
use crate::cc::ccsd::{CcsdResult, Combined, Virtuals, amplitude_equations};
use crate::cc::factorized::{self as factorised, Dimensions, Factorization, Origin, Reference};
use crate::cc::system::{self, System};
use crate::cc::tensor::Tensor;
use crate::cc::triples::AMPLITUDE_CONSISTENCY;

/// The step of the difference formulas, as a fraction of the Euclidean norm
/// of the vector the product is taken with.
///
/// The formulas are exact for the polynomials they are applied to, so the
/// step trades only rounding against rounding: a larger step makes the
/// cubic and quartic terms of the shifted residuals larger, a smaller one
/// divides the rounding of each evaluation by less. For a residual whose
/// terms grow as `(1 + 2u)⁴` at a relative step `u`, the rounding of the
/// derivative, `∝ (1 + 2u)⁴ / u`, is smallest at `u = 1/6`; an eighth is
/// near that and a power of two.
pub const STENCIL_STEP: f64 = 0.125;

/// Fitting error budgeted on an excitation energy per atom, in Hartree, when
/// the factors are a density fit.
///
/// A heuristic, labelled as one on the term. An excitation energy is first
/// order in the integrals that a correlation-fitting set reproduces least
/// well — `(ij|ab)` and `(ij|kl)`, which carry no occupied–virtual pair —
/// where a correlation energy is second order in the ones it fits best, so
/// RI-MP2's per-atom figure is not enough: on water in cc-pVDZ (frozen core,
/// four singlets) over cc-pVDZ-RIFIT the errors are `2.2e-4` to `4.7e-4` Eh
/// with the SCF's orbital energies and up to `2.7e-4` with the mean field
/// from the fit, against `3e-4` Eh of RI-MP2 figure; over
/// def2-universal-JKFIT they are below `2.6e-5`. Three times the RI-MP2
/// figure covers the worst of these by a factor of two on that one molecule,
/// and is not a bound.
pub const FIT_ERROR_PER_ATOM: f64 = 3e-4;

/// A factorised EOM-CCSD result and what its factors say about themselves.
#[derive(Debug, Clone)]
pub struct FactorizedEom {
    /// The result, in the dense module's own type: singlets only, no
    /// transition properties and no Λ, each state's budget carrying the
    /// factorisation term beside the method and numeric terms.
    pub eom: EomResult,
    /// The factors' own error measure, evaluated at the ground-state
    /// amplitudes.
    pub factorization: Factorization,
    /// The factorisation error budgeted on every excitation energy, in
    /// Hartree: the half-width of each state's factorisation term.
    pub excitation_error: f64,
    /// The storage the calculation was admitted for, [`workspace_bytes`].
    pub workspace_bytes: u64,
}

/// Peak storage a factorised EOM-CCSD calculation is admitted for, in bytes.
///
/// In doubles, for `o` correlated occupied and `v` virtual orbitals, `N`
/// vectors, `t` threads and a Davidson subspace of `m` vectors: factorised
/// CCSD's blocks and ladder factor, kept throughout; then the larger of what
/// preparing them holds and what the iteration holds — one residual
/// evaluation (as in [`crate::cc::factorized::ccsd::workspace_bytes`]), the
/// ground-state amplitudes, the shifted amplitudes and the two differences
/// of the product (`5 (o·v + o²v²)`), the CIS matrix with its eigenvectors
/// and the eigensolver's copy (`3 (ov)²`), and five vectors of `o·v + o²v²`
/// per subspace vector. Rounded up to a mebibyte. The caller's factors are
/// additional.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings [`run`] refuses at these
/// sizes, no occupied or no virtual orbital, and an overflowing count;
/// [`QError::Unsupported`] for triplets and for a subspace above
/// [`super::MAX_SUBSPACE`].
pub fn workspace_bytes(
    dimensions: Dimensions,
    settings: &EomSettings,
    threads: usize,
) -> Result<u64> {
    check_settings(settings)?;
    check_spin(settings)?;
    let (o, v) = (dimensions.active_occupied, dimensions.virtuals);
    if o == 0 || v == 0 {
        return Err(invalid(
            "corr.eom",
            "an excitation needs an occupied and a virtual orbital".into(),
        ));
    }
    // The sector's own index arithmetic is in machine words.
    let addressable = o
        .checked_mul(v)
        .and_then(|ov| ov.checked_mul(ov)?.checked_add(ov));
    if addressable.is_none() {
        return Err(invalid("corr.eom", "workspace byte count overflow".into()));
    }
    let subspace = plans(o, v, settings)?
        .iter()
        .fold(0, |m, p| m.max(p.subspace));
    let count = || -> Option<u128> {
        let parts = crate::cc::factorized::ccsd::parts(dimensions, threads)?;
        let (o, v, m) = (o as u128, v as u128, subspace as u128);
        let ov = o.checked_mul(v)?;
        let vector = ov.checked_add(ov.checked_mul(ov)?)?;
        let iterating = parts
            .residual
            .checked_add(vector.checked_mul(5)?)?
            .checked_add(ov.checked_mul(ov)?.checked_mul(3)?)?
            .checked_add(vector.checked_mul(m)?.checked_mul(5)?)?;
        parts.kept.checked_add(parts.preparing.max(iterating))
    };
    count()
        .and_then(system::mebibytes)
        .ok_or_else(|| invalid("corr.eom", "workspace byte count overflow".into()))
}

/// Triplets are the dense module's.
fn check_spin(settings: &EomSettings) -> Result<()> {
    if settings.triplets == 0 {
        return Ok(());
    }
    Err(QError::Unsupported {
        what: format!(
            "{} triplet states from factorised EOM-CCSD; only singlets are computed here",
            settings.triplets
        ),
        hint: Some(
            "the product is the derivative of the closed-shell amplitude equations, which a \
             triplet vector leaves; the dense entry point corr::cc::eom::run computes triplets"
                .into(),
        ),
    })
}

/// The derivative of the amplitude equations at the ground-state amplitudes.
struct Jacobian<'a> {
    sys: &'a System,
    combined: &'a Combined,
    virtuals: Virtuals<'a>,
    t1: Tensor,
    t2: Tensor,
}

impl Jacobian<'_> {
    /// The right-hand sides of the amplitude equations at `(t1, t2)`.
    fn right_hand_sides(&self, ctx: &Ctx, t1: &Tensor, t2: &Tensor) -> Result<(Tensor, Tensor)> {
        amplitude_equations(ctx, self.sys, self.combined, self.virtuals, t1, t2)
    }

    /// `ε_i − ε_a` and `ε_i + ε_j − ε_a − ε_b`, in the order of a sector
    /// vector: what the right-hand sides leave out of each equation, times
    /// the amplitude.
    fn gap(&self, index: usize) -> f64 {
        let (o, v) = (self.sys.shape.o, self.sys.shape.v);
        let (eo, ev) = (&self.sys.eo, &self.sys.ev);
        let ov = o * v;
        if index < ov {
            return eo[index / v] - ev[index % v];
        }
        let k = index - ov;
        let (ij, ab) = (k / (v * v), k % (v * v));
        eo[ij / o] + eo[ij % o] - ev[ab / v] - ev[ab % v]
    }

    /// The Euclidean norm of the amplitude equations' residual at the
    /// ground-state amplitudes.
    fn residual_norm(&self, ctx: &Ctx) -> Result<f64> {
        let (r1, r2) = self.right_hand_sides(ctx, &self.t1, &self.t2)?;
        let mut squared = 0.0;
        for (index, (rhs, t)) in r1
            .data()
            .iter()
            .chain(r2.data())
            .zip(self.t1.data().iter().chain(self.t2.data()))
            .enumerate()
        {
            let residual = rhs - self.gap(index) * t;
            squared += residual * residual;
        }
        Ok(squared.sqrt())
    }

    /// `T + h·X` for a sector vector `x = (x₁, x₂)`.
    fn shifted(&self, x: &[f64], h: f64) -> Result<(Tensor, Tensor)> {
        let ov = self.t1.data().len();
        if ov + self.t2.data().len() != x.len() {
            return Err(QError::Internal {
                location: "corr/cc/eom/factorized".into(),
                message: format!(
                    "a sector vector of {} elements for {} amplitudes",
                    x.len(),
                    ov + self.t2.data().len()
                ),
            });
        }
        let mut t1 = self.t1.clone();
        let mut t2 = self.t2.clone();
        for (t, d) in t1.data_mut().iter_mut().zip(&x[..ov]) {
            *t += h * d;
        }
        for (t, d) in t2.data_mut().iter_mut().zip(&x[ov..]) {
            *t += h * d;
        }
        Ok((t1, t2))
    }

    /// The step `h` for a vector, or `None` for the zero vector.
    fn step(x: &[f64]) -> Option<f64> {
        let mut squared = 0.0;
        for value in x {
            squared += value * value;
        }
        let size = squared.sqrt();
        (size.is_finite() && size > 0.0).then(|| STENCIL_STEP / size)
    }

    /// `⟨μ|[H̄, R]|Φ⟩` in the singlet sector's coordinates: the five-point
    /// derivative of the residual along `x`.
    fn sigma(&self, ctx: &Ctx, x: &[f64]) -> Result<Vec<f64>> {
        let Some(h) = Self::step(x) else {
            return Ok(vec![0.0; x.len()]);
        };
        // near = Ω(h) − Ω(−h), far = Ω(2h) − Ω(−2h); the diagonal Fock
        // term, linear, is added exactly afterwards.
        let mut near = vec![0.0; x.len()];
        let mut far = vec![0.0; x.len()];
        for (sign, multiple) in [(1.0, 1.0), (-1.0, 1.0), (1.0, 2.0), (-1.0, 2.0)] {
            ctx.check_cancelled()?;
            let (t1, t2) = self.shifted(x, sign * multiple * h)?;
            let (r1, r2) = self.right_hand_sides(ctx, &t1, &t2)?;
            let target = if multiple > 1.0 { &mut far } else { &mut near };
            for (acc, value) in target.iter_mut().zip(r1.data().iter().chain(r2.data())) {
                *acc += sign * value;
            }
        }
        let scale = 1.0 / (12.0 * h);
        Ok(near
            .iter()
            .zip(&far)
            .zip(x)
            .enumerate()
            .map(|(index, ((n, f), d))| (8.0 * n - f) * scale - self.gap(index) * d)
            .collect())
    }

    /// `⟨Φ|[H̄, R]|Φ⟩`: the derivative of the CCSD energy functional along
    /// `x`, a quadratic, by the central difference.
    fn reference_product(&self, x: &[f64]) -> Result<f64> {
        let Some(h) = Self::step(x) else {
            return Ok(0.0);
        };
        let (p1, p2) = self.shifted(x, h)?;
        let (m1, m2) = self.shifted(x, -h)?;
        let plus = system::correlation_energy(self.sys, p1.data(), p2.data());
        let minus = system::correlation_energy(self.sys, m1.data(), m2.data());
        Ok((plus - minus) / (2.0 * h))
    }
}

/// The amplitudes' correlation energy, recomputed in the factorised
/// Hamiltonian, is the one recorded with them.
fn check_energy(sys: &System, ccsd: &CcsdResult) -> Result<()> {
    let recomputed = system::correlation_energy(sys, &ccsd.t1, &ccsd.t2);
    let mismatch = (recomputed - ccsd.correlation).abs();
    if mismatch.is_nan() || mismatch > AMPLITUDE_CONSISTENCY {
        return Err(invalid(
            "corr.eom",
            format!(
                "the amplitudes give a CCSD correlation energy of {recomputed:.12} Eh on this \
                 factorised reference, not the {:.12} Eh recorded with them; they belong to \
                 another calculation",
                ccsd.correlation
            ),
        ));
    }
    Ok(())
}

/// `r₀ = ⟨Φ|[H̄, R]|Φ⟩ / ω` of each root.
fn reference_weights(jacobian: &Jacobian<'_>, roots: &Roots) -> Result<Vec<f64>> {
    let mut r0 = Vec::with_capacity(roots.vectors.len());
    for (x, energy) in roots.vectors.iter().zip(&roots.energies) {
        let weight = jacobian.reference_product(x)? / energy;
        if !weight.is_finite() {
            return Err(QError::Numeric {
                operation: "eom-ccsd".into(),
                message: format!(
                    "a singlet root has excitation energy {energy:e} Eh, for which the \
                     reference weight r0 is not defined"
                ),
            });
        }
        r0.push(weight);
    }
    Ok(r0)
}

/// Singlet EOM-EE-CCSD excited states of the closed-shell CCSD ground state
/// `ccsd` on the factorised `reference`.
///
/// `ccsd` must be the result of [`crate::cc::factorized::ccsd::run`] on this
/// same reference (its `ccsd` field); its frozen-core count is used, and its
/// amplitudes are checked — energy and residual, in the factorised
/// Hamiltonian — before anything is built on them. The settings are the
/// dense module's with `triplets` zero; the result is the dense module's
/// type with singlets only, no transition properties and no Λ.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an open-shell reference, for
/// triplets, for factors that are linearly dependent by count, for a
/// subspace above [`super::MAX_SUBSPACE`], and for a problem whose
/// [`workspace_bytes`] is above
/// [`crate::cc::factorized::MAX_WORKSPACE_BYTES`]; [`QError::InvalidInput`]
/// for settings out of range, more roots than the singlet space holds, a
/// reference with nothing to excite, inconsistent arrays, factors that do
/// not match the basis or their stated origin, orbitals that are not
/// orthonormal, and amplitudes that do not match the reference in shape or
/// energy or do not solve its amplitude equations within
/// [`AMPLITUDE_RESIDUAL_TOLERANCE`]; [`QError::MemoryExceeded`] when the
/// workspace does not fit the budget; [`QError::Numeric`] — carrying the
/// iteration history — for roots that do not converge within
/// `max_iterations` and for a complex pair among the requested roots; and
/// [`QError::Cancelled`] on cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ccsd: &CcsdResult,
    settings: &EomSettings,
) -> Result<FactorizedEom> {
    let ctx = ctx.child("corr/eom-ccsd/factorized");
    ctx.check_cancelled()?;
    check_settings(settings)?;
    check_spin(settings)?;
    let shape = factorised::shape(reference, Some(ccsd.frozen_core))?;
    let (o, v) = (shape.o, shape.v);
    if o == 0 {
        return Err(invalid(
            "corr.eom",
            "every occupied orbital is frozen: there is no electron to excite".into(),
        ));
    }
    check_amplitudes(ccsd, o, v)?;
    let plan = plans(o, v, settings)?[0];
    let bytes = workspace_bytes(
        Dimensions::of(&shape, &reference.factors),
        settings,
        rayon::current_num_threads(),
    )?;
    factorised::check_ceiling("EOM-CCSD", &shape, reference.factors.vectors, bytes)?;
    let _workspace = Reservation::new(&ctx, bytes)?;
    let (sys, factored) = factorised::prepare_ccsd(&ctx, reference, shape)?;

    check_energy(&sys, ccsd)?;
    let virtuals = Virtuals::Factored(&factored);
    let combined = Combined::new(&sys, virtuals)?;
    let jacobian = Jacobian {
        sys: &sys,
        combined: &combined,
        virtuals,
        t1: Tensor::from_data(&[o, v], ccsd.t1.clone())?,
        t2: Tensor::from_data(&[o, o, v, v], ccsd.t2.clone())?,
    };
    let amplitude_residual = jacobian.residual_norm(&ctx)?;
    if amplitude_residual.is_nan() || amplitude_residual > AMPLITUDE_RESIDUAL_TOLERANCE {
        return Err(invalid(
            "corr.eom",
            format!(
                "the supplied amplitudes do not solve the CCSD equations of this factorised \
                 reference: the residual norm is {amplitude_residual:.3e} Eh, above \
                 {AMPLITUDE_RESIDUAL_TOLERANCE:e}. Converge the CCSD calculation further \
                 before building excited states on it"
            ),
        ));
    }

    // Guesses from configuration interaction singles over the stored blocks.
    let oovv = &sys.ladder()?.oovv;
    let singles = cis_with(
        &ctx,
        Spin::Singlet,
        &fock_matrix(&sys),
        o,
        v,
        |i, a, j, b| sys.ovov.at4(i, a, j, b),
        |i, j, a, b| oovv.at4(i, j, a, b),
    )?;
    let sector = plan.sector;
    let diagonal = sector.diagonal(&sys.eo, &sys.ev);
    let start = guesses(&plan, &singles, &diagonal);
    drop(singles);

    let spin_ctx = ctx.child(Spin::Singlet.label());
    let mut apply = |x: &[f64]| -> Result<Vec<f64>> {
        let mut x = x.to_vec();
        sector.project(&mut x);
        jacobian.sigma(&spin_ctx, &x)
    };
    let roots = solve_with(&spin_ctx, &mut apply, plan, &diagonal, start, settings)?;

    let r0 = reference_weights(&jacobian, &roots)?;
    let factorization = factorised::measure(reference, &shape, &ccsd.t1, &ccsd.t2);
    let term = excitation_term(reference, &factorization);
    let excitation_error = term.plus;
    let mut all = states(&sys, &roots, &r0, None, ccsd)?;
    for state in &mut all {
        state.budget.push(term.clone());
    }
    all.sort_by(|p, q| p.excitation_energy.total_cmp(&q.excitation_energy));
    if all.iter().any(|state| !state.excitation_energy.is_finite()) {
        return Err(QError::Numeric {
            operation: "eom-ccsd".into(),
            message: "an excitation energy is not finite".into(),
        });
    }
    Ok(FactorizedEom {
        eom: EomResult {
            states: all,
            ground_state_energy: sys.reference_energy + ccsd.correlation,
            amplitude_residual,
            active_occupied: o,
            virtuals: v,
            frozen_core: shape.frozen,
            convergence: vec![roots.convergence],
            lambda: None,
        },
        factorization,
        excitation_error,
        workspace_bytes: bytes,
    })
}

/// The factorisation term of an excitation energy, and its half-width.
///
/// Cholesky factors: factorised CCSD's heuristic, the same scale, applied
/// to the excitation energy. A fit: [`FIT_ERROR_PER_ATOM`] per atom, not
/// RI-MP2's per-atom figure, which the excitation energies of a fit over a
/// correlation set were measured to exceed.
fn excitation_term(reference: &Reference<'_>, factorization: &Factorization) -> ErrorTerm {
    let mut term = factorization.error_term();
    let source = term.source.take().unwrap_or_default();
    match reference.factors.origin {
        Origin::Cholesky { .. } => {
            term.source = Some(format!(
                "{source}; the correlation-energy scale applied to the excitation energy, \
                 uncalibrated for it"
            ));
        }
        Origin::DensityFitting {
            auxiliary, n_atoms, ..
        } => {
            let width = FIT_ERROR_PER_ATOM * n_atoms as f64;
            term.minus = width;
            term.plus = width;
            term.source = Some(format!(
                "density fitting over {auxiliary} ({} vectors); {FIT_ERROR_PER_ATOM:.0e} Eh per \
                 atom on an excitation energy, a scale measured on one molecule and not a bound",
                factorization.vectors
            ));
        }
    }
    term
}

#[cfg(test)]
mod tests;
