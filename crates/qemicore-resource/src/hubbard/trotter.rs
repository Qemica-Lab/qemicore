//! Second-order Trotter phase estimation of the square-lattice Hubbard model:
//! per-step gate counts, the Trotter error constant, the step count for a
//! target energy error, and the totals.
//!
//! # The sources, and what was transcribed from where
//!
//! **Campbell**, "Early fault-tolerant simulations of the Hubbard model",
//! Quantum Sci. Technol. 7, 015007 (2022), read as arXiv:2012.09238v4:
//!
//! - Eqs. (9)–(10): the split-operator error constants `W_SO1`, `W_SO2`, and
//!   `W_SO ≤ min` of the two. Eq. (20) with Eqs. (D8)–(D10): the plaquette
//!   constant `W_PLAQ ≤ W_SO2 + (3/24)‖[[R^p, R^g], R^g]‖₁`.
//! - Sec. III and Eqs. (E3)–(E13): a plaquette step is `12L²` T gates and
//!   `4L²` equal-angle Z rotations. Theorem 2 and Eq. (E16): with Hamming
//!   weight phasing in batches of `m`, `{4L²α/m, 12L², 4L²⌊log₂m + 1⌋/m}`
//!   Toffolis, T gates and rotations, `α = m − w(m)`.
//! - Eqs. (F3)–(F7): `N_PE = (3^{3/2}·0.76π/2)·W^{1/2}/δ^{3/2}` Trotter steps
//!   for a combined Trotter and phase-estimation error `δ`, at the step size
//!   `t = (δ/3W)^{1/2}`. Eq. (F4): `1.15 log₂(N_R/(Δ_HT t)) + 9.2` T gates per
//!   synthesised rotation. Eqs. (F9)–(F10): the total, with `δ = (1 − x)ε` and
//!   `Δ_HT = xε`.
//! - Table II caption: `N_Q = 2L² + α + 2` logical qubits.
//!
//! **Kivlichan, Gidney, Berry, Wiebe, `McClean`, Sun, Jiang, Rubin, Fowler,
//! Aspuru-Guzik, Neven and Babbush**, "Improved fault-tolerant quantum
//! simulation of condensed-phase correlated electrons via Trotterization",
//! Quantum 4, 296 (2020), read as arXiv:1902.10673v4:
//!
//! - Eqs. (8)–(12): the same phase-estimation accounting, which Campbell's
//!   Appendix F restates with the split already optimised.
//! - Table 6: the numerically evaluated split-operator Trotter error norm
//!   `W_SO` at `τ = 1`, `U = 4` and `U = 8`, for `L = 4..16`. A *table*, not a
//!   formula: it is typed in below, and a lattice or coupling outside it is
//!   refused.
//! - Appendices D.2–D.3: a split-operator step spends `3N/2` rotations on the
//!   interaction and one per plane wave of nonzero kinetic energy on the
//!   hopping; the fast fermionic Fourier transform costs 8 T gates on four
//!   qubits and 26 on eight, is applied `2dM^{d−1}` times with spin, and twice
//!   per step; and "the 16 × 16 FFFT with spin uses 4608 T and 128 Toffoli
//!   gates".
//!
//! # What reproduces, and what does not
//!
//! Campbell's Table I — the error constant and the per-step T and rotation
//! counts for all three schemes — is reproduced to its two printed figures at
//! every lattice size it lists, and Table II's logical qubits to the integer;
//! `crates/qemicore-resource/tests/hubbard_tables.rs` holds both.
//!
//! Table II's *totals* are not reproduced to two figures. With the batch
//! `m = L²/2` — the largest the paper's own condition "`m` is a factor of
//! `L²/2`" allows — the Toffoli totals here sit within 8% of the printed ones
//! on all twenty-six rows, and the T totals within 9% for `L ≤ 20`; for
//! `L ≥ 22` the printed T totals stop falling with `L` and this model's are
//! 8–18% below them. Most printed rows *are* matched to two figures by
//! Eq. (E16) evaluated at some batch that is not a factor (`m = 35` at
//! `L = 8`, for instance), which makes the per-step counts fractional; the
//! paper does not say which batch it used, so this module does not guess,
//! refuses a batch its formula is not stated for, and carries
//! [`TOTALS_UNVERIFIED`] on every plaquette estimate.
//!
//! Kivlichan's Tables 1 and 2 are not reproduced and their totals are not
//! offered: the per-step counts behind them come from the authors' code
//! running Hamming weight phasing over a term order the paper describes in
//! prose (Sec. 2.1, "we compute these costs numerically"), and a transcription
//! of Eq. (15) misses the printed Toffoli counts by a factor of two. So the
//! split-operator schemes here take no Hamming-weight ancillas.
//!
//! # Two readings, both stated
//!
//! **A stray `τ`.** Appendix Eqs. (C2)–(C3) print `u²τ‖H_h‖`; the main-text
//! Eqs. (9)–(10) print `u²‖H_h‖`. `‖H_h‖` already carries one power of `τ`, so
//! only the main-text form has the dimension of energy cubed, and that is the
//! one used. The two agree at `τ = 1`, which is all the tables cover.
//!
//! **The corollary at `L = 4`.** Eqs. (9)–(10) rest on Corollary 1,
//! `‖[T_i, H_h]‖ = 4√5 τ²`, which the paper computes at `L = 5` and states for
//! "`L ≥ 4`". Recomputing it from the matrices gives `4√5` from `L = 5` up but
//! `4√6` on the `4 × 4` torus, where a site's second neighbours wrap onto each
//! other; Lemma 2 then gives `W_SO1 ≤ 87.7` at `u/τ = 4` where Eq. (9) gives
//! the `86.6` Table I prints. The published formula is kept, because the
//! published row is what a reader will compare against, and [`SIDE_FOUR_NOTE`]
//! is added to every `L = 4` model string: at that size the constant is the
//! paper's, 1.3% below what its own lemma establishes.
//!
//! **Toffoli equivalents.** [`Estimate::cost`] folds T gates into the
//! [`Cost`] shape at four per Toffoli, the convention [`crate::counts`]
//! already declares, so a physical estimate built from it distils the right
//! number of T states. Campbell's Fig. 2 instead counts `N_TOF + N_T/2`,
//! assuming a catalyst turns one Toffoli state into two T gates; that figure
//! is [`Estimate::catalysed_toffolis`], reported beside the other and never
//! mixed with it.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use super::{Lattice, hopping_norm, nonzero_kinetic_modes, plaquette_commutator_norm};
use crate::encoding::Cost;

/// Fraction of the error budget given to rotation synthesis, `x`.
///
/// Campbell, below Eq. (F10): "Numerically, we find that x ∼ 0.01 is a good
/// choice for the Hubbard model."
pub const DEFAULT_SYNTHESIS_FRACTION: f64 = 0.01;

/// `0.76π`: phase-estimation error is `0.76π/(N_PE t)` (Kivlichan Eq. (9),
/// Campbell Eq. (F3)).
const PHASE_ESTIMATION_NUMERATOR: f64 = 0.76 * std::f64::consts::PI;

/// T gates per synthesised rotation at error `ε`: `1.15 log₂(1/ε) + 9.2`
/// (Kivlichan Eq. (10), Campbell Eq. (F4)).
const SYNTHESIS_SLOPE: f64 = 1.15;
/// The additive constant of the same expression.
const SYNTHESIS_OFFSET: f64 = 9.2;

/// T gates per Toffoli when a [`Cost`] is built: [`crate::counts::T_PER_TOFFOLI`].
const T_PER_TOFFOLI: u64 = crate::counts::T_PER_TOFFOLI;

/// Carried by every plaquette estimate: what was and was not held to a table.
pub const TOTALS_UNVERIFIED: &str = "UNVERIFIED AGAINST TABLE: at m = L^2/2 Campbell Table II's Toffoli totals are within 8% of this model's and its T totals within 9% for L <= 20 and up to 18% above for L >= 22, not equal to two figures; the batch size behind the table is not stated";

/// Added to the model string at `L = 4`, where Corollary 1 of Campbell does
/// not hold as printed; see the module docs.
pub const SIDE_FOUR_NOTE: &str = "NOTE L = 4: Corollary 1's ||[T_i,H_h]|| = 4 sqrt(5) tau^2 is 4 sqrt(6) tau^2 on the 4 x 4 torus, so the printed Eqs. (9)-(10) used here sit about 1% below the bound Lemma 2 establishes";

/// Carried by every split-operator estimate.
pub const SPLIT_TOTALS_UNVERIFIED: &str = "UNVERIFIED AGAINST TABLE: no source tabulates a split-operator total without Hamming weight phasing; Kivlichan Tables 1-2 use ancilla-grouped counts from the authors' code, which are not reconstructed here";

/// Which second-order Trotter step is costed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// Campbell's plaquette Trotterization; any even `L`.
    Plaquette,
    /// Kivlichan *et al.*'s split-operator step with the fast fermionic
    /// Fourier transform and their numerically tabulated error norm.
    SplitOperatorFfft,
    /// The same circuit with Campbell's shifted interaction (one rotation per
    /// site instead of three) and his analytic error bound, "SO-FFFT+".
    SplitOperatorFfftPlus,
}

impl Scheme {
    /// Name, for the result.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Plaquette => "hubbard-plaquette-trotter",
            Self::SplitOperatorFfft => "hubbard-split-operator-ffft",
            Self::SplitOperatorFfftPlus => "hubbard-split-operator-ffft-plus",
        }
    }
}

/// What a run asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The model.
    pub lattice: Lattice,
    /// The Trotter step.
    pub scheme: Scheme,
    /// Total additive error `ε` in the estimated energy, in the unit of
    /// [`Lattice::hopping`]. Required: the sources use `0.0051 L² τ` at
    /// `u/τ = 4`, half a percent of the ground-state energy.
    pub precision: f64,
    /// Fraction `x` of `ε` given to rotation synthesis.
    pub synthesis_fraction: f64,
    /// Logical ancillas allotted to Hamming weight phasing; zero for none.
    /// Plaquette only. Campbell's Table II allots `L²/2`.
    pub hwp_ancillas: u64,
}

/// Non-Clifford gates of one Trotter step, Campbell's `{N_TOF, N_T, N_R}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepCounts {
    /// Toffoli gates.
    pub toffolis: u64,
    /// T gates that appear directly in the circuit.
    pub t_gates: u64,
    /// Arbitrary-angle Z rotations still to be synthesised.
    pub rotations: u64,
    /// Hamming-weight-phasing batch `m`; one when no ancillas are used.
    pub batch: u64,
    /// Ancillas the batch occupies, `α = m − w(m)`.
    pub ancillas_used: u64,
}

/// The Trotter error constant `W` — the error of one step of length `s` is at
/// most `W s³` — and the pieces it was assembled from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorConstant {
    /// The constant the step count uses, in energy cubed.
    pub value: f64,
    /// Campbell Eq. (9); `None` for the tabulated Kivlichan norm.
    pub so1: Option<f64>,
    /// Campbell Eq. (10).
    pub so2: Option<f64>,
    /// `(3/24)‖[[R^p, R^g], R^g]‖₁`, Eqs. (D8)–(D10); plaquette only.
    pub plaquette_extra: Option<f64>,
    /// `‖H_h‖`, in energy.
    pub hopping_norm: f64,
}

/// The estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// The scheme's name.
    pub scheme: &'static str,
    /// Spin orbitals, `2L²`: the system register.
    pub system_qubits: u64,
    /// The Trotter error constant.
    pub error_constant: ErrorConstant,
    /// Gates of one step.
    pub step: StepCounts,
    /// Trotter steps, `⌈N_PE⌉` of Eq. (F7).
    pub steps: u64,
    /// Length of one step, `t = (δ/3W)^{1/2}`, in inverse energy.
    pub step_time: f64,
    /// `W t³`: the per-step error in the eigenphase. The linearisation behind
    /// the step count needs it at most one (Kivlichan below Eq. (7)).
    pub step_error: f64,
    /// T gates per synthesised rotation, Eq. (F4).
    pub t_per_rotation: f64,
    /// Toffoli gates in total, `steps × step.toffolis`.
    pub toffolis: u64,
    /// T gates in total, direct and synthesised, `steps × ⌈N_T + N_R N_HT⌉`.
    pub t_gates: u64,
    /// `toffolis + t_gates/2` rounded up: Campbell's Fig. 2 measure, which
    /// assumes a catalysed Toffoli-to-two-T conversion.
    pub catalysed_toffolis: u64,
    /// Logical qubits, `2L² + α + 2` with `α` the ancillas *allotted*
    /// (Campbell Table II caption).
    pub logical_qubits: u64,
    /// What this estimate was and was not held to.
    pub table_check: &'static str,
    /// The formulas, constants and sources.
    pub model: String,
}

impl Estimate {
    /// T gates of one step once rotations are synthesised, rounded up.
    #[must_use]
    pub fn t_gates_per_step(&self) -> u64 {
        self.t_gates / self.steps
    }

    /// The same estimate in the block-encoding [`Cost`] shape, so the
    /// [`crate::qec`] and [`crate::factory`] layers apply unchanged.
    ///
    /// T gates are folded in at four per Toffoli, rounded up per step, so
    /// `4 × toffolis` — what [`crate::counts::analyze`] reports as the T count
    /// — is this estimate's all-T total to within three per step.
    ///
    /// # Errors
    /// [`QError::Numeric`] if a product leaves the `u64` range.
    pub fn cost(&self) -> Result<Cost> {
        let per_step = self
            .step
            .toffolis
            .checked_add(self.t_gates_per_step().div_ceil(T_PER_TOFFOLI))
            .ok_or_else(|| overflow("Toffoli equivalents per step"))?;
        let toffolis = per_step
            .checked_mul(self.steps)
            .ok_or_else(|| overflow("Toffoli equivalents"))?;
        Ok(Cost {
            encoding: self.scheme,
            toffolis_per_step: per_step,
            steps: self.steps,
            toffolis,
            logical_qubits: self.logical_qubits,
            rotation_bits: 0,
            model: format!(
                "{} Folded into Toffoli equivalents at {T_PER_TOFFOLI} T gates per Toffoli, \
                 rounded up per step; `steps` are Trotter steps, not walk steps.",
                self.model
            ),
        })
    }
}

/// Kivlichan *et al.* Table 6, columns `W_SO, U = 4` and `W_SO, U = 8`, at
/// `τ = 1`, rows `4 × 4` to `16 × 16`. Two printed figures each.
const KIVLICHAN_TABLE_6: [(usize, f64, f64); 13] = [
    (4, 1.4e3, 4.1e3),
    (5, 2.1e3, 6.4e3),
    (6, 3.1e3, 9.2e3),
    (7, 4.2e3, 1.3e4),
    (8, 5.5e3, 1.6e4),
    (9, 6.9e3, 2.1e4),
    (10, 8.5e3, 2.6e4),
    (11, 1.0e4, 3.1e4),
    (12, 1.2e4, 3.7e4),
    (13, 1.4e4, 4.3e4),
    (14, 1.7e4, 5.0e4),
    (15, 1.9e4, 5.8e4),
    (16, 2.2e4, 6.6e4),
];

/// The split-operator Trotter error norm Kivlichan *et al.* tabulate.
///
/// The table is at `τ = 1`; `W` is an energy cubed, so a model with another
/// `τ` and the same `u/τ` scales it by `τ³`.
///
/// # Errors
/// [`QError::Unsupported`] for a lattice side or a coupling ratio the table
/// does not list. The norm is the output of the authors' numerics, and no
/// formula for it is given to evaluate elsewhere.
pub fn kivlichan_error_norm(lattice: &Lattice) -> Result<f64> {
    lattice.validate()?;
    let ratio = lattice.interaction / lattice.hopping;
    let row = KIVLICHAN_TABLE_6
        .iter()
        .find(|(side, _, _)| *side == lattice.side);
    let tabulated = match row {
        Some(&(_, at_four, _)) if (ratio - 4.0).abs() < 1e-9 => Some(at_four),
        Some(&(_, _, at_eight)) if (ratio - 8.0).abs() < 1e-9 => Some(at_eight),
        _ => None,
    };
    tabulated
        .map(|w| w * lattice.hopping.powi(3))
        .ok_or_else(|| QError::Unsupported {
            what: format!(
                "the Kivlichan et al. split-operator Trotter error norm at L = {}, u/tau = {ratio}",
                lattice.side
            ),
            hint: Some(
                "Table 6 of arXiv:1902.10673v4 lists L = 4..16 at u/tau = 4 and 8 only, as \
                 numerical output with no formula; use the split-operator-ffft-plus or plaquette \
                 scheme, whose constant is Campbell's analytic bound"
                    .into(),
            ),
        })
}

/// Campbell Eqs. (9)–(10): `(W_SO1, W_SO2)` and `‖H_h‖` for the periodic
/// `L × L` model.
///
/// # Errors
/// As [`Lattice::validate`].
pub fn split_operator_bounds(lattice: &Lattice) -> Result<(f64, f64, f64)> {
    lattice.validate()?;
    let (u, tau) = (lattice.interaction, lattice.hopping);
    #[expect(
        clippy::cast_precision_loss,
        reason = "L^2 is at most MAX_SIDE^2, far below 2^53"
    )]
    let sites = lattice.sites() as f64;
    let hopping = tau * hopping_norm(lattice.side)?;
    // u τ² L² (√5 + 8): Eq. (19) carries 2√5 + 16 and the bounds halve it.
    let star = u * tau * tau * sites * (5f64.sqrt() + 8.0);
    // Eq. (9): W_SO1 <= (u²/12)‖H_h‖ + (uτ²/12) L² (√5 + 8).
    let so1 = u * u / 12.0 * hopping + star / 12.0;
    // Eq. (10): W_SO2 <= (uτ²/6) L² (√5 + 8) + (u²/24)‖H_h‖.
    let so2 = star / 6.0 + u * u / 24.0 * hopping;
    Ok((so1, so2, hopping))
}

/// The Trotter error constant of a scheme.
///
/// # Errors
/// As [`Lattice::validate`]; [`QError::InvalidInput`] for the plaquette scheme
/// on an odd lattice; [`QError::Unsupported`] where
/// [`kivlichan_error_norm`] has no row.
pub fn error_constant(ctx: &Ctx, lattice: &Lattice, scheme: Scheme) -> Result<ErrorConstant> {
    let (so1, so2, hopping) = split_operator_bounds(lattice)?;
    Ok(match scheme {
        Scheme::SplitOperatorFfft => ErrorConstant {
            value: kivlichan_error_norm(lattice)?,
            so1: None,
            so2: None,
            plaquette_extra: None,
            hopping_norm: hopping,
        },
        // "we prove that W_SO <= min[W_SO1, W_SO2]", above Eq. (9).
        Scheme::SplitOperatorFfftPlus => ErrorConstant {
            value: so1.min(so2),
            so1: Some(so1),
            so2: Some(so2),
            plaquette_extra: None,
            hopping_norm: hopping,
        },
        Scheme::Plaquette => {
            // Eqs. (D8)–(D10): W_extra2 = (3/24)‖[[R^p, R^g], R^g]‖₁.
            let extra = 3.0 / 24.0
                * lattice.hopping.powi(3)
                * plaquette_commutator_norm(ctx, lattice.side)?;
            ErrorConstant {
                // Eq. (20): W_PLAQ <= W_SO2 + W_extra2.
                value: so2 + extra,
                so1: Some(so1),
                so2: Some(so2),
                plaquette_extra: Some(extra),
                hopping_norm: hopping,
            }
        }
    })
}

/// T gates of the `2 × 2dM^{d−1} = 8L` fast fermionic Fourier transforms of
/// one split-operator step, with the Toffolis the 16-qubit transform's
/// catalysed rotations add (Kivlichan App. D.2).
fn ffft_gates(side: usize) -> Result<(u64, u64)> {
    let transforms = 8 * side as u64;
    match side {
        // "a cost of 8 T gates for the 4-qubit case, 26 for the 8-qubit case".
        4 => Ok((0, transforms * 8)),
        8 => Ok((0, transforms * 26)),
        // "The 16 × 16 FFFT with spin uses 4608 T and 128 Toffoli gates",
        // applied to the momentum basis and back.
        16 => Ok((2 * 128, 2 * 4608)),
        _ => Err(QError::Unsupported {
            what: format!("the fast fermionic Fourier transform cost at L = {side}"),
            hint: Some(
                "Appendix D.2 of arXiv:1902.10673v4 states the T cost of the 4-, 8- and 16-qubit \
                 transforms only, and the transform exists only for L a power of two; the \
                 plaquette scheme covers every even L"
                    .into(),
            ),
        }),
    }
}

/// The gates of one Trotter step.
///
/// `hwp_ancillas` is the ancilla allotment for Hamming weight phasing. The
/// batch is the largest `m` dividing `L²/2` — the condition under which
/// Eq. (E16) is stated — whose `α = m − w(m)` fits the allotment; `m = 1`
/// always does and gives the counts without phasing.
///
/// # Errors
/// [`QError::InvalidInput`] for a side outside the lattice domain, an odd side
/// with the plaquette scheme, or ancillas with a split-operator scheme;
/// [`QError::Unsupported`] for a split-operator lattice whose transform cost
/// the source does not state.
pub fn step_counts(scheme: Scheme, side: usize, hwp_ancillas: u64) -> Result<StepCounts> {
    let modes = nonzero_kinetic_modes(side)?;
    let sites = (side as u64) * (side as u64);
    match scheme {
        Scheme::Plaquette => {
            if !side.is_multiple_of(2) {
                return Err(QError::InvalidInput {
                    field: "hubbard.side".into(),
                    message: format!(
                        "lattice side {side} is odd; plaquette Trotterization is costed for \
                         even L (Campbell 2022, Sec. III: the odd case is left out \"for brevity\")"
                    ),
                });
            }
            let half = sites / 2;
            let batch = (1..=half)
                .rev()
                .find(|m| half.is_multiple_of(*m) && m - u64::from(m.count_ones()) <= hwp_ancillas)
                .unwrap_or(1);
            let alpha = batch - u64::from(batch.count_ones());
            let batches = half / batch;
            // ⌊log₂ m + 1⌋ is the bit length of m (Theorem 2).
            let rotations_per_batch = u64::from(u64::BITS - batch.leading_zeros());
            Ok(StepCounts {
                // Eq. (E16): 4L²α/m = 8 (L²/2m) α.
                toffolis: 8 * batches * alpha,
                // Eq. (E3) with N_plaq = {0, 8, 2}: 3 tile steps of 4L² T gates.
                t_gates: 12 * sites,
                // Eq. (E16): 4L²⌊log₂ m + 1⌋/m.
                rotations: 8 * batches * rotations_per_batch,
                batch,
                ancillas_used: alpha,
            })
        }
        Scheme::SplitOperatorFfft | Scheme::SplitOperatorFfftPlus => {
            if hwp_ancillas != 0 {
                return Err(QError::Unsupported {
                    what: "Hamming weight phasing in a split-operator Trotter step".into(),
                    hint: Some(
                        "Kivlichan et al. group the split-operator rotations numerically in \
                         their own code (arXiv:1902.10673v4, Sec. 2.1) and give no closed count; \
                         set hwp_ancillas to zero, or use the plaquette scheme"
                            .into(),
                    ),
                });
            }
            let (toffolis, t_gates) = ffft_gates(side)?;
            // App. D.2: 3N/2 = 3L² rotations for the interaction; Campbell's
            // shifted interaction needs L² (Sec. II). App. D.3: zero rotations
            // are not counted and the halved hopping layers merge, leaving one
            // rotation per plane wave of nonzero kinetic energy and spin.
            let interaction = if scheme == Scheme::SplitOperatorFfft {
                3 * sites
            } else {
                sites
            };
            Ok(StepCounts {
                toffolis,
                t_gates,
                rotations: interaction + 2 * modes,
                batch: 1,
                ancillas_used: 0,
            })
        }
    }
}

/// Estimate second-order Trotter phase estimation of the Hubbard ground-state
/// energy to additive error `settings.precision`.
///
/// # Errors
/// [`QError::InvalidInput`] for a lattice, precision or synthesis fraction
/// outside the formulas' domain, including a precision so loose that the
/// per-step error `W t³` exceeds one; [`QError::Unsupported`] where a source
/// gives no number to transcribe; [`QError::Numeric`] if a total leaves the
/// `u64` range; [`QError::Cancelled`] if `ctx` is cancelled.
pub fn run(ctx: &Ctx, settings: &Settings) -> Result<Estimate> {
    let lattice = settings.lattice;
    lattice.validate()?;
    if !(settings.precision.is_finite() && settings.precision > 0.0) {
        return Err(QError::InvalidInput {
            field: "hubbard.precision".into(),
            message: format!(
                "target energy error {} must be positive and finite",
                settings.precision
            ),
        });
    }
    let x = settings.synthesis_fraction;
    if !(x.is_finite() && x > 0.0 && x < 1.0) {
        return Err(QError::InvalidInput {
            field: "hubbard.synthesis_fraction".into(),
            message: format!(
                "synthesis fraction {x} must lie strictly between 0 and 1: it splits the error \
                 as delta = (1 - x) eps and Delta_HT = x eps"
            ),
        });
    }
    ctx.check_cancelled()?;
    let step = step_counts(settings.scheme, lattice.side, settings.hwp_ancillas)?;
    let constant = error_constant(ctx, &lattice, settings.scheme)?;
    let w = constant.value;

    // Below Eq. (F9): δ = (1 − x)ε and Δ_HT = xε.
    let delta = (1.0 - x) * settings.precision;
    let synthesis = x * settings.precision;
    // Eq. (F7): N_PE = (3^{3/2}·0.76π/2) W^{1/2}/δ^{3/2}.
    let raw_steps = 3f64.powf(1.5) * PHASE_ESTIMATION_NUMERATOR / 2.0 * w.sqrt() / delta.powf(1.5);
    // Δ_TS = δ/3 = W t², below Eq. (F9).
    let step_time = (delta / (3.0 * w)).sqrt();
    let step_error = w * step_time.powi(3);
    if step_error.is_nan() || step_error > 1.0 {
        return Err(QError::InvalidInput {
            field: "hubbard.precision".into(),
            message: format!(
                "at this precision one Trotter step has W t^3 = {step_error:.3e} > 1; the step \
                 count assumes the eigenphase error is W t^3, which Kivlichan et al. use only \
                 while W t^3 <= 1 (below Eq. (7)); ask for a tighter precision"
            ),
        });
    }
    let steps = count(raw_steps.ceil().max(1.0), "Trotter steps")?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "rotation counts are at most 4 MAX_SIDE^2, far below 2^53"
    )]
    let rotations = step.rotations as f64;
    // Eq. (F4): N_HT = 1.15 log₂(N_R/(Δ_HT t)) + 9.2.
    let t_per_rotation =
        SYNTHESIS_SLOPE * (rotations / (synthesis * step_time)).log2() + SYNTHESIS_OFFSET;
    // Eq. (F9): N_R N_HT + N_T per step, rounded up to whole gates.
    let t_per_step = count(
        (rotations * t_per_rotation).ceil(),
        "synthesised T gates per step",
    )?
    .checked_add(step.t_gates)
    .ok_or_else(|| overflow("T gates per step"))?;
    let t_gates = t_per_step
        .checked_mul(steps)
        .ok_or_else(|| overflow("T gates"))?;
    let toffolis = step
        .toffolis
        .checked_mul(steps)
        .ok_or_else(|| overflow("Toffoli gates"))?;
    let catalysed_toffolis = toffolis
        .checked_add(t_gates.div_ceil(2))
        .ok_or_else(|| overflow("catalysed Toffoli count"))?;
    // Table II caption: N_Q = 2L² + α + 2, "+2" being one qubit for phase
    // estimation and one for repeat-until-success synthesis.
    let logical_qubits = lattice.spin_orbitals() + settings.hwp_ancillas + 2;

    let table_check = if settings.scheme == Scheme::Plaquette {
        TOTALS_UNVERIFIED
    } else {
        SPLIT_TOTALS_UNVERIFIED
    };
    let model = describe(
        settings,
        &step,
        w,
        steps,
        step_time,
        t_per_rotation,
        table_check,
    );
    Ok(Estimate {
        scheme: settings.scheme.name(),
        system_qubits: lattice.spin_orbitals(),
        error_constant: constant,
        step,
        steps,
        step_time,
        step_error,
        t_per_rotation,
        toffolis,
        t_gates,
        catalysed_toffolis,
        logical_qubits,
        table_check,
        model,
    })
}

/// The model string: every formula with its equation number, every input.
fn describe(
    settings: &Settings,
    step: &StepCounts,
    w: f64,
    steps: u64,
    step_time: f64,
    t_per_rotation: f64,
    table_check: &str,
) -> String {
    let lattice = settings.lattice;
    let x = settings.synthesis_fraction;
    let side_note = if lattice.side == 4 && settings.scheme != Scheme::SplitOperatorFfft {
        SIDE_FOUR_NOTE
    } else {
        ""
    };
    let constant_source = match settings.scheme {
        Scheme::Plaquette => {
            "W_PLAQ <= W_SO2 + (3/24)||[[R^p,R^g],R^g]||_1, Campbell Eqs. (10), (20), (D8)-(D10)"
        }
        Scheme::SplitOperatorFfftPlus => "W_SO <= min(W_SO1, W_SO2), Campbell Eqs. (9)-(10)",
        Scheme::SplitOperatorFfft => "W_SO from Kivlichan et al. Table 6 (numerical, two figures)",
    };
    format!(
        "{} on the periodic {L} x {L} Hubbard model, tau = {tau}, u = {u}: second-order Trotter \
         phase estimation after Campbell, arXiv:2012.09238v4, and Kivlichan et al., \
         arXiv:1902.10673v4. Error constant W = {w:.6e} ({constant_source}). One step is \
         {{N_TOF, N_T, N_R}} = {{{}, {}, {}}} with Hamming-weight batch m = {} using {} of {} \
         allotted ancillas (Campbell Eq. (E16); Kivlichan App. D.2-D.3 for the split-operator \
         counts). Steps N_PE = ceil(3^(3/2) 0.76 pi/2 W^(1/2)/delta^(3/2)) = {steps} at step \
         length t = (delta/3W)^(1/2) = {step_time:.6e}, delta = (1 - x) eps, Delta_HT = x eps, \
         x = {x}, eps = {eps} (Eqs. (F5)-(F10)); {t_per_rotation:.3} T gates per rotation by \
         1.15 log2(N_R/(Delta_HT t)) + 9.2 (Eq. (F4)). Logical qubits 2L^2 + alpha + 2 (Table II \
         caption), excluding magic-state factories, routing and any T catalyst. W is an \
         operator-norm bound, so the step count is an upper bound. {table_check}. {side_note}",
        settings.scheme.name(),
        step.toffolis,
        step.t_gates,
        step.rotations,
        step.batch,
        step.ancillas_used,
        settings.hwp_ancillas,
        L = lattice.side,
        tau = lattice.hopping,
        u = lattice.interaction,
        eps = settings.precision,
    )
}

/// A count that must fit, or the estimate is refused rather than saturated.
fn count(value: f64, what: &str) -> Result<u64> {
    if !value.is_finite() || value < 0.0 || value >= 2f64.powi(63) {
        return Err(QError::Numeric {
            operation: "hubbard trotter cost".into(),
            message: format!("{what} came out as {value}, which is not a count this build holds"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite, non-negative and below 2^63 on the line above"
    )]
    Ok(value as u64)
}

fn overflow(what: &str) -> QError {
    QError::Numeric {
        operation: "hubbard trotter cost".into(),
        message: format!("{what} exceeds the u64 range; no saturated count is reported"),
    }
}
