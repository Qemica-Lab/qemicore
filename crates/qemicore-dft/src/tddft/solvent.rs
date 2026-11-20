//! Vertical excitations in a dielectric continuum: linear-response (LR) and
//! perturbative state-specific (ptSS / cLR) nonequilibrium solvation.
//!
//! # The physics in one paragraph
//!
//! The ground state is solved in equilibrium with the solvent, at the static
//! dielectric constant `ε_s`. A vertical excitation is faster than the
//! solvent's nuclei, so only the electronic (optical, `ε∞ = n²`) part of the
//! polarisation can follow it; the orientational part stays frozen at the
//! ground state's value. Two published prescriptions add that fast response
//! to an excitation energy, and they measure different things (Herbert
//! 2022, §5):
//!
//! ```text
//! LR    ω  from (A + K_∞) with K_∞ the fast reaction field of the transition density
//! ptSS  ω = ω⁽⁰⁾ + ½ ΔV·q_∞(ΔV) = ω⁽⁰⁾ + ½ Tr[ΔP F_∞(ΔP)]
//! ```
//!
//! `ω⁽⁰⁾` is the excitation energy in the frozen ground-state reaction field —
//! the response problem on the solvated orbitals with no solvent kernel
//! (Herbert's zeroth-order "PTE" level). `ΔP` is the excited state's density
//! change and `F_∞(ΔP)` the Fock-like potential of the fast charges it
//! induces. The LR term depends on the transition density and vanishes for a
//! dark state; the ptSS term depends on the density change and is the one
//! that captures charge-transfer and polar-state stabilisation. The
//! corrected linear response (cLR) of Caricato et al. (2006) is this ptSS
//! correction evaluated with a TDDFT excited-state density.
//!
//! # Which density
//!
//! **Unrelaxed.** `ΔP` here is the unrelaxed one-particle difference density
//! of the response vectors,
//!
//! ```text
//! ΔP = C_v (X Xᵀ + Y Yᵀ) C_vᵀ − C_o (Xᵀ X + Yᵀ Y) C_oᵀ        (spin-summed, singlet or triplet)
//! ```
//!
//! not the relaxed (Z-vector) density Caricato et al. and Herbert use: the
//! Z-vector equations of TDA/TDDFT are not implemented in this engine
//! ([`super::OutOfScope::StateGradient`]). Orbital relaxation usually
//! shrinks a density change, so the unrelaxed correction tends to be larger
//! in magnitude; every result is labelled [`DifferenceDensity::Unrelaxed`].
//!
//! # Everything a state gets
//!
//! With `Q_∞ = ½ Tr[ΔP F_∞(ΔP)] ≤ 0` and `Q_s = ½ Tr[ΔP F_s(ΔP)] ≤ Q_∞`, all
//! first order in the solvent and at the ground-state geometry:
//!
//! | Quantity | Expression | Meaning |
//! |---|---|---|
//! | absorption | `ω⁽⁰⁾ + Q_∞` | vertical, slow polarisation frozen (ptSS/cLR) |
//! | equilibrium | `ω⁽⁰⁾ + Q_s` | the excited state with the solvent fully relaxed to it |
//! | emission | `ω⁽⁰⁾ + 2Q_s − Q_∞` | vertical return from that state, slow part frozen at the excited state |
//! | reorganisation | `Q_∞ − Q_s ≥ 0` | the solvent reorganisation energy λ; absorption − emission = 2λ |
//!
//! The emission entry is the solvent part of a Stokes shift only: the
//! excited state's geometry is not relaxed, and its density is the
//! unrelaxed one of the ground-state field. The orderings
//! `equilibrium ≤ absorption ≤ ω⁽⁰⁾` and `LR(ε_s) ≤ LR(ε∞) ≤ ω⁽⁰⁾` follow from
//! the reaction-field kernel being negative semidefinite and growing with ε.
//!
//! # Uncertainty
//!
//! Each state's budget carries the eigensolver residuals and, when both
//! prescriptions were computed, their spread `|ptSS − LR|` as a heuristic
//! method term: the two answer the same question under different
//! approximations, and neither is a bound on the other. The dielectric
//! model's own error, and the missing non-electrostatic (dispersion,
//! Pauli) excited-state terms, are not estimated.
//!
//! # Layering
//!
//! The continuum enters only through [`FockResponse`] — the optical and the
//! static response of a density change — and, for the reference, through
//! [`super::Molecular::with_environment`]. This crate never names
//! `qemicore-solv`; `qemicore_solv::nonequilibrium` provides both responses.

use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_scf::driver::trace_product;
use qemicore_scf::fock::FockResponse;
use qemicore_tensor::dense::Matrix;

use super::{Excitations, Reference, State, casida, tda};

/// The two responses of a continuum to a density change.
#[derive(Clone, Copy)]
pub struct Continuum<'a> {
    /// The fast (optical, `ε∞`) polarisation.
    pub optical: &'a dyn FockResponse,
    /// The full (static, `ε_s`) polarisation: the model the ground state was
    /// solved in.
    pub statics: &'a dyn FockResponse,
}

impl std::fmt::Debug for Continuum<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Continuum")
            .field("optical", &self.optical.name())
            .field("statics", &self.statics.name())
            .finish()
    }
}

/// Which reaction field the linear-response kernel carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kernel {
    /// The optical response: nonequilibrium LR, the vertical-absorption choice.
    #[default]
    Nonequilibrium,
    /// The static response: equilibrium LR, for a solvent relaxed to the state.
    Equilibrium,
    /// No kernel: only the zeroth-order solve and the state-specific terms.
    None,
}

impl Kernel {
    /// Lower-case name for messages and provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Nonequilibrium => "nonequilibrium",
            Self::Equilibrium => "equilibrium",
            Self::None => "none",
        }
    }
}

/// Which response problem is solved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Problem {
    /// The Tamm–Dancoff approximation ([`tda::run`]; CIS on a Hartree–Fock
    /// reference).
    #[default]
    TammDancoff,
    /// The full problem ([`casida::run`]; TDHF on a Hartree–Fock reference).
    Full,
}

/// What [`run`] solves.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Settings {
    /// The excitation request, as for the vacuum solvers.
    pub excitations: super::Settings,
    /// TDA or the full problem.
    pub problem: Problem,
    /// The linear-response kernel.
    pub kernel: Kernel,
}

/// Which excited-state density the state-specific terms use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferenceDensity {
    /// The unrelaxed difference density of the response vectors, without
    /// orbital relaxation (no Z-vector).
    Unrelaxed,
}

/// The linear-response state matched to a zeroth-order state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matched {
    /// Index into [`Solvated::linear_response`]'s states.
    pub index: usize,
    /// Its excitation energy, in Hartree.
    pub energy: f64,
    /// `|⟨X⁽⁰⁾|X⟩| / (‖X⁽⁰⁾‖ ‖X‖)`, the excitation-amplitude overlap it was
    /// matched by.
    pub overlap: f64,
}

/// The state-specific solvent terms of one zeroth-order state, in Hartree.
#[derive(Debug, Clone, PartialEq)]
pub struct StateSpecific {
    /// `ω⁽⁰⁾`: the excitation energy in the frozen ground-state field.
    pub zeroth_order: f64,
    /// `Q_∞ = ½ Tr[ΔP F_∞(ΔP)]`, never positive.
    pub optical: f64,
    /// `Q_s = ½ Tr[ΔP F_s(ΔP)]`, at most `Q_∞`.
    pub statics: f64,
    /// Nonequilibrium vertical absorption, `ω⁽⁰⁾ + Q_∞` (ptSS/cLR).
    pub absorption: f64,
    /// The excited state in equilibrium with the solvent, `ω⁽⁰⁾ + Q_s`.
    pub equilibrium: f64,
    /// Vertical emission from that state, `ω⁽⁰⁾ + 2Q_s − Q_∞`.
    pub emission: f64,
    /// Solvent reorganisation energy `λ = Q_∞ − Q_s`.
    pub reorganisation: f64,
    /// `Tr ΔP` over the virtual block: electrons moved, `⟨X|X⟩ + ⟨Y|Y⟩`.
    pub moved_electrons: f64,
    /// The linear-response state with the largest amplitude overlap, when a
    /// kernel was solved.
    pub linear_response: Option<Matched>,
    /// Eigensolver residuals and, when both exist, the ptSS–LR spread.
    pub budget: Budget,
}

/// Excitations in a continuum, both ways.
#[derive(Debug, Clone)]
pub struct Solvated {
    /// The response problem on the solvated orbitals with no solvent kernel.
    pub zeroth_order: Excitations,
    /// The same problem with the chosen kernel; `None` for [`Kernel::None`].
    pub linear_response: Option<Excitations>,
    /// The kernel used.
    pub kernel: Kernel,
    /// One entry per zeroth-order state, in its order.
    pub states: Vec<StateSpecific>,
    /// The density the state-specific terms use.
    pub density: DifferenceDensity,
    /// Names of the two responses, for provenance.
    pub responses: [&'static str; 2],
    /// Conditions a reader must know about.
    pub warnings: Vec<String>,
    /// Why no dielectric-model error is given.
    pub method_error: &'static str,
}

/// The statement attached in place of a dielectric-model error term.
pub const METHOD_ERROR: &str = "not estimated: the continuum's own error (cavity, missing \
    dispersion and Pauli terms of the excited state) has no calibration here; the budget \
    carries the eigensolver residuals and, where both were computed, the spread between the \
    ptSS and LR prescriptions as a heuristic model-form term";

/// Overlap below which a linear-response state is reported as not clearly
/// the zeroth-order state it was matched to.
pub const MATCH_WARNING: f64 = 0.5;

/// The unrelaxed spin-summed difference density of a state, in the AO basis:
/// `C_v (XXᵀ + YYᵀ) C_vᵀ − C_o (XᵀX + YᵀY) C_oᵀ`.
///
/// # Errors
/// Refuses amplitudes that do not fit the reference.
pub fn difference_density(reference: &Reference<'_>, state: &State) -> Result<Matrix<f64>> {
    let (o, v) = (reference.occupied(), reference.virtuals());
    let block = |amplitudes: &[f64]| -> Result<Matrix<f64>> {
        if amplitudes.len() != o * v {
            return Err(QError::InvalidInput {
                field: "tddft.solvent.state".into(),
                message: "the state's amplitudes do not fit this reference".into(),
            });
        }
        Matrix::from_col_major(v, o, amplitudes.to_vec())
    };
    let x = block(&state.x)?;
    let mut particle = x.matmul(&x.transpose())?;
    let mut hole = x.transpose().matmul(&x)?;
    if let Some(y) = &state.y {
        let y = block(y)?;
        particle = particle.axpy(1.0, &y.matmul(&y.transpose())?)?;
        hole = hole.axpy(1.0, &y.transpose().matmul(&y)?)?;
    }
    let virtuals = reference.virtual_orbitals();
    let occupied = reference.occupied_orbitals();
    let added = virtuals.matmul(&particle)?.matmul(&virtuals.transpose())?;
    let removed = occupied.matmul(&hole)?.matmul(&occupied.transpose())?;
    added.axpy(-1.0, &removed)
}

/// `½ Tr[ΔP F(ΔP)]` for a spin-summed density change `ΔP`: the polarisation
/// energy of the change alone in `response`, never positive for a
/// continuum. Exactly zero when the response is an exact zero matrix.
///
/// # Errors
/// Propagates the response's failures; refuses a malformed response matrix.
pub fn polarisation_energy(
    ctx: &Ctx,
    reference: &Reference<'_>,
    response: &dyn FockResponse,
    change: &Matrix<f64>,
) -> Result<f64> {
    let half = reference.half_density();
    let spin = Matrix::zeros(change.rows(), change.cols()).axpy(0.5, change)?;
    let potential = response.response(ctx, [half, half], [&spin, &spin])?;
    let potential = potential.alpha();
    if potential.rows() != change.rows()
        || potential.cols() != change.cols()
        || !potential.all_finite()
    {
        return Err(QError::Numeric {
            operation: "tddft/solvent".into(),
            message: format!(
                "the response {} returned a malformed or nonfinite AO matrix",
                response.name()
            ),
        });
    }
    if potential.max_abs() == 0.0 {
        return Ok(0.0);
    }
    Ok(0.5 * trace_product(change, potential))
}

fn solve(ctx: &Ctx, reference: &Reference<'_>, settings: Settings) -> Result<Excitations> {
    match settings.problem {
        Problem::TammDancoff => tda::run(ctx, reference, settings.excitations),
        Problem::Full => casida::run(ctx, reference, settings.excitations),
    }
}

/// The best normalised excitation-amplitude overlap of `state` among
/// `candidates`. `X` alone is compared: in the full problem `⟨X|X⟩ > 1`, so
/// each vector is normalised first.
fn matched(state: &State, candidates: &[State]) -> Option<Matched> {
    let length = |x: &[f64]| x.iter().map(|a| a * a).sum::<f64>().sqrt();
    candidates
        .iter()
        .enumerate()
        .map(|(index, other)| Matched {
            index,
            energy: other.energy,
            overlap: (state
                .x
                .iter()
                .zip(&other.x)
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / (length(&state.x) * length(&other.x)))
            .abs(),
        })
        .max_by(|a, b| a.overlap.total_cmp(&b.overlap))
}

/// One state's budget: the residuals of the zeroth-order state and its LR
/// partner, and the ptSS–LR spread when a partner exists.
fn state_budget(
    residual: f64,
    partner: Option<Matched>,
    partner_residual: Option<f64>,
    (state_specific, label): (f64, &str),
) -> Budget {
    let mut budget = Budget::new();
    let residual = partner_residual.unwrap_or(0.0).max(residual);
    budget.push(ErrorTerm {
        kind: TermKind::Numeric,
        minus: residual,
        plus: residual,
        basis: ConfidenceBasis::Heuristic,
        coverage: None,
        calibration: None,
        source: Some(
            "largest eigensolver residual norm of the zeroth-order and matched \
             linear-response states; energy errors are second order in it"
                .into(),
        ),
    });
    if let Some(partner) = partner {
        let spread = (state_specific - partner.energy).abs();
        budget.push(ErrorTerm {
            kind: TermKind::Method,
            minus: spread,
            plus: spread,
            basis: ConfidenceBasis::Heuristic,
            coverage: None,
            calibration: None,
            source: Some(format!(
                "spread between the {label} ptSS (unrelaxed difference density) and LR \
                 (transition density) excitation energies; two approximations to one \
                 quantity, not a bound"
            )),
        });
    }
    budget
}

/// Excitations of a solvated closed-shell reference, with linear-response
/// and perturbative state-specific nonequilibrium solvation.
///
/// `reference` must be the ground state solved in the continuum's static
/// field, validated against a Fock matrix that contains that field
/// ([`super::Molecular::with_environment`]), and must not carry an
/// environment of its own. Two solves run on it: one with no solvent kernel
/// (the zeroth-order states, on which the state-specific terms are built)
/// and, unless [`Kernel::None`], one with the chosen kernel. A triplet
/// request gets no kernel contribution — its total transition density is
/// zero — so its LR states equal the zeroth-order ones.
///
/// With both responses at `ε = 1` every number is the vacuum one to the bit.
///
/// # Errors
/// Refuses a reference that already carries an environment. Otherwise as
/// [`tda::run`] or [`casida::run`] for each solve, and propagates the
/// responses' failures and cancellation.
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    continuum: Continuum<'_>,
    settings: Settings,
) -> Result<Solvated> {
    let ctx = &ctx.child("solvent");
    if let Some(existing) = reference.environment() {
        return Err(QError::InvalidInput {
            field: "tddft.solvent.reference".into(),
            message: format!(
                "the reference already carries the environment {}; hand over the reference \
                 without one and the continuum separately",
                existing.name()
            ),
        });
    }
    let zeroth_order = solve(ctx, reference, settings)?;
    let kernel = match settings.kernel {
        Kernel::Nonequilibrium => Some(continuum.optical),
        Kernel::Equilibrium => Some(continuum.statics),
        Kernel::None => None,
    };
    let linear_response = match kernel {
        Some(kernel) => {
            let with = reference.clone().with_environment(Some(kernel));
            Some(solve(ctx, &with, settings)?)
        }
        None => None,
    };

    let mut warnings = Vec::new();
    let mut states = Vec::with_capacity(zeroth_order.states.len());
    for (position, state) in zeroth_order.states.iter().enumerate() {
        ctx.check_cancelled()?;
        let change = difference_density(reference, state)?;
        let optical = polarisation_energy(ctx, reference, continuum.optical, &change)?;
        let statics = polarisation_energy(ctx, reference, continuum.statics, &change)?;
        let partner = linear_response
            .as_ref()
            .and_then(|lr| matched(state, &lr.states));
        if let Some(partner) = partner.filter(|p| p.overlap < MATCH_WARNING) {
            warnings.push(format!(
                "zeroth-order state {} overlaps no linear-response state by more than {:.2} \
                 (best {:.3}): the kernel mixes its character",
                position + 1,
                MATCH_WARNING,
                partner.overlap
            ));
        }
        let absorption = state.energy + optical;
        let equilibrium = state.energy + statics;
        let state_specific = match settings.kernel {
            Kernel::Equilibrium => (equilibrium, "equilibrium"),
            _ => (absorption, "nonequilibrium"),
        };
        let partner_residual = partner.and_then(|p| {
            linear_response
                .as_ref()
                .map(|lr| lr.states[p.index].residual)
        });
        let budget = state_budget(state.residual, partner, partner_residual, state_specific);
        states.push(StateSpecific {
            zeroth_order: state.energy,
            optical,
            statics,
            absorption,
            equilibrium,
            emission: state.energy + 2.0 * statics - optical,
            reorganisation: optical - statics,
            moved_electrons: state.x_norm + state.y_norm,
            linear_response: partner,
            budget,
        });
    }
    Ok(Solvated {
        zeroth_order,
        linear_response,
        kernel: settings.kernel,
        states,
        density: DifferenceDensity::Unrelaxed,
        responses: [continuum.optical.name(), continuum.statics.name()],
        warnings,
        method_error: METHOD_ERROR,
    })
}
