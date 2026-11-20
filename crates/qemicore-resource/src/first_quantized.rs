//! First-quantized plane-wave qubitization: the one-norm, the Toffoli cost of
//! one block-encoding step, the step count and the logical qubits, as
//! functions of the electron number, the plane-wave cutoff and the cell volume.
//!
//! This is the representation the plane-wave SCF shares, and the route whose
//! cost grows with the number of *electrons* and only logarithmically with the
//! number of basis functions: the system register is `3ηn_p` qubits for `η`
//! electrons in `N = (2^{n_p} − 1)³` plane waves.
//!
//! # The source, and what was transcribed from where
//!
//! Su, Berry, Wiebe, Rubin and Babbush, "Fault-tolerant quantum simulation of
//! chemistry in first quantization", PRX Quantum 2, 040332 (2021), read as
//! arXiv:2105.12767v3. Everything below is Theorem 4 and what it cites:
//!
//! - Eq. (125): the Toffolis of one step, term by term in [`step_toffolis`].
//! - Eqs. (126)–(130): `λ`, with the success probability `p_ν` of preparing
//!   the `1/‖ν‖` state (Eq. (128)), its amplified form (Eq. (129)) and the
//!   equal-superposition factor `P_eq` (Eq. (130)); `Ps` is Eqs. (59)–(60).
//! - Eq. (71): `λ′_T = 6ηπ² 2^{2(n_p−1)}/Ω^{2/3}`. Eqs. (25) and (123)–(124):
//!   `λ_U`, `λ_V` with the lattice sum `λ_ν` replaced by the prepared
//!   `λ_ν^α` at `α = 1`.
//! - Eqs. (131)–(134): the error budget, `ε² ≥ ε_pha² + (ε_M + ε_R + ε_T)²`.
//! - Eq. (91): `Er(x) = min_k(2^k + ⌈2^{−k}x⌉)`.
//! - Appendix C.1, items 1–16: the logical qubits, and Eq. (C1): the
//!   `⌈πλ/(2ε_pha)⌉` steps.
//!
//! The lattice sums of Eqs. (123), (128) and (133) run over
//! `G₀ = [−(N^{1/3}−1), N^{1/3}−1]³ \ {0}` with the nested boxes
//! `μ = ⌊log₂ max_w|ν_w|⌋ + 2` of Eq. (105). They are *definitions*, so they
//! are computed — over sorted triples with their multiplicities, the ceiling
//! of Eq. (123) in exact integer arithmetic — and the tests redo them by brute
//! force over the whole cube.
//!
//! # Table VII is not reproduced
//!
//! The paper's only table of totals, Table VII (ethylene carbonate and
//! `LiPF₆` in `Ω = 10⁵ a₀³` at four cutoffs), is **not** reproduced. With the
//! register widths that minimise the Toffoli count — the selection rule the
//! paper describes below Theorem 4 — this module's Toffoli totals are within
//! 8% of the printed ones and its logical qubits 4–7% *above* them (1491
//! against 1395 on the first row). The paper does not print the widths
//! `n_M`, `n_R`, `n_T`, `b_r` behind its rows, and describes two further
//! refinements (the exact sum of Eq. (135) and `α ≠ 1`) without saying whether
//! the table used them; a smaller `n_M` would account for most of the qubit
//! difference. No width is tuned to close the gap. Every estimate carries
//! [`TABLE_UNVERIFIED`], and `tests/first_quantized_tables.rs` holds the
//! measured deviation with both numbers.
//!
//! The Toffoli gap is not a width the paper leaves out. On four rows
//! (`η = 46` at `N = 2¹⁵, 2¹⁸, 2²¹`, `η = 72` at `N = 2¹⁸`) the printed total
//! is below this module's minimum over *every* width, and the two refinements
//! above, credited generously, still leave two of them above it. The table's
//! `N` column is `2^{3n_p}` rather than Eq. (22)'s `(2^{n_p} − 1)³`, but a
//! larger box only raises `λ`. Whatever the table was computed with, it is
//! not Theorem 4 as printed with the stated `Ω`, `ε` and `λ_ζ = η`; no
//! explicit input is offered, because none was found that closes it.
//!
//! # Three readings, all stated
//!
//! **`n_μ = n_p + 1`.** Eqs. (106) and (128) print `2^{n_μ+1}` in the
//! denominator of `p_ν`; Eq. (104) prints `2^{n_p+2}`. Appendix C item 9(b)
//! settles it: "`μ` takes values from 2 to `n_μ = n_p + 1`". With that reading
//! `p_ν` is "a constant around 1/4", as the paper says below Eq. (106), and
//! the tests check that it is.
//!
//! **The unary-iteration term.** Table II and Eq. (72) cost the controlled
//! swaps of the momentum registers at `12ηn_p + 4η − 8`; Eq. (125) carries
//! `12ηn_p` only. The theorem is what is transcribed, so `4η − 8` is *not* in
//! [`Estimate::toffolis_per_step`]; it is reported beside it as
//! [`Estimate::swap_iteration_toffolis`], because a reader costing the circuit
//! of Section II B would add it.
//!
//! **`b_r` for the three-state superposition.** Eq. (125) writes
//! `2(2n_p + 2b_r − 7)` where Table II writes `2(2n_p + 9)`, the value at
//! `b_r = 8` that Eq. (130)'s `Ps(3, 8)` also assumes. The two agree at the
//! default [`DEFAULT_ROTATION_BITS`]; at any other `b_r` Eq. (125) is used as
//! printed.
//!
//! # What is not here
//!
//! The interaction-picture algorithm (Theorem 5), the `U = 0` electron-gas
//! costing behind the paper's figures (it is plotted, not given as a formula,
//! so a system with no nuclear charge is refused), the exact-sum and `α ≠ 1`
//! refinements of Eqs. (135)–(136), and pseudopotentials: Theorem 4 is an
//! all-electron costing. The GTH-pseudopotential algorithm of Berry *et al.*
//! (2024), which re-costs this block encoding on a general Bravais lattice
//! rather than adding a term to it, is [`pseudopotential`].

pub mod pseudopotential;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::encoding::Cost;

/// Bits `b_r` for the ancilla rotation of each equal-superposition
/// preparation. Eight: the value the paper fixes for the three-state
/// superposition ("it is highly efficient to take `b_r = 8`", above Eq. (63)).
pub const DEFAULT_ROTATION_BITS: u32 = 8;

/// Fewest bits per momentum component: `N^{1/3} = 2^{n_p} − 1 = 3`.
pub const MIN_MOMENTUM_BITS: u32 = 2;

/// Most bits per momentum component this build sums the reciprocal lattice
/// for: `N = 255³ ≈ 1.7 × 10⁷` plane waves, about three million sorted
/// triples.
pub const MAX_MOMENTUM_BITS: u32 = 8;

/// Widest `n_M`, `n_R` or `n_T` accepted; the ceiling of Eq. (123) is exact
/// in 128-bit integers up to here.
pub const MAX_REGISTER_BITS: u32 = 60;

/// Carried by every estimate of this module.
pub const TABLE_UNVERIFIED: &str = "UNVERIFIED AGAINST TABLE: Su et al. Table VII is not reproduced; with Toffoli-minimising register widths this model's Toffoli totals are within 8% of its rows and its logical qubits 4-7% above them, and the widths behind the table are not printed";

/// The simulated system.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct System {
    /// Electrons, `η`.
    pub electrons: u64,
    /// Sum of the nuclear charges, `λ_ζ = Σ_ℓ ζ_ℓ`; equal to `η` for a neutral
    /// all-electron cell.
    pub nuclear_charge: u64,
    /// Cell volume `Ω`, in cubic bohr. The cell is cubic.
    pub volume: f64,
    /// Bits per momentum component, `n_p`: `N = (2^{n_p} − 1)³` plane waves.
    pub momentum_bits: u32,
}

impl System {
    /// Plane waves, `N = (2^{n_p} − 1)³`.
    #[must_use]
    pub fn plane_waves(&self) -> u64 {
        let side = (1_u64 << self.momentum_bits.min(20)) - 1;
        side * side * side
    }
}

/// The register widths Theorem 4 leaves to be chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Registers {
    /// `n_M`: bits of the inequality test preparing the `1/‖ν‖` state.
    pub inequality_bits: u32,
    /// `n_R`: bits per component of a nuclear position.
    pub position_bits: u32,
    /// `n_T`: bits of the rotation selecting `T` against `U + V`.
    pub selection_bits: u32,
    /// Whether the `1/‖ν‖` preparation is amplitude-amplified (`a = 3`).
    pub amplified: bool,
}

/// What a run asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The system.
    pub system: System,
    /// Total RMS error `ε` in the energy, in Hartree.
    pub precision: f64,
    /// `b_r`. See [`DEFAULT_ROTATION_BITS`].
    pub rotation_bits: u32,
    /// The register widths, or `None` to take those that minimise the Toffoli
    /// count over every width up to [`MAX_REGISTER_BITS`].
    pub registers: Option<Registers>,
}

/// The reciprocal-lattice sums of one cutoff and one `n_M`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatticeSums {
    /// `λ_ν = Σ_{ν∈G₀} 1/‖ν‖²`, Eq. (25).
    pub lambda_nu: f64,
    /// `λ_ν¹ = Σ ⌈M(2^{μ−2}/‖ν‖)²⌉/(M 2^{2μ−4})`, Eq. (123) at `α = 1`.
    pub lambda_nu_prepared: f64,
    /// `p_ν`, Eq. (128).
    pub success_probability: f64,
    /// `Σ_{ν∈G₀} 1/‖ν‖`, the sum in Eq. (133).
    pub inverse_norm_sum: f64,
}

/// The error budget of Eqs. (131)–(134), in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Errors {
    /// `ε_M`, Eq. (132): finite `M` in the `1/‖ν‖` preparation.
    pub preparation: f64,
    /// `ε_R`, Eq. (133): finite nuclear-position precision.
    pub position: f64,
    /// `ε_T`, Eq. (134): the rotation selecting `T`.
    pub selection: f64,
    /// `ε_pha = (ε² − (ε_M + ε_R + ε_T)²)^{1/2}`, Eq. (131).
    pub phase_estimation: f64,
}

/// The estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// Plane waves, `N`.
    pub plane_waves: u64,
    /// The system register, `3ηn_p` qubits.
    pub system_qubits: u64,
    /// `λ`, Eq. (126) or (127), in Hartree.
    pub lambda: f64,
    /// `λ′_T`, Eq. (71).
    pub lambda_kinetic: f64,
    /// `λ_U¹`, Eq. (124).
    pub lambda_external: f64,
    /// `λ_V¹`, Eq. (124).
    pub lambda_electron: f64,
    /// The lattice sums behind them.
    pub sums: LatticeSums,
    /// `P_eq`, Eq. (130).
    pub equal_superposition_success: f64,
    /// The widths used, chosen or given.
    pub registers: Registers,
    /// The error budget.
    pub errors: Errors,
    /// Toffolis of one step, Eq. (125) as printed.
    pub toffolis_per_step: u64,
    /// `4η − 8`: in Table II and Eq. (72), not in Eq. (125), not in the total.
    pub swap_iteration_toffolis: u64,
    /// Steps, `⌈πλ/(2ε_pha)⌉`, Eq. (C1).
    pub steps: u64,
    /// Toffolis in total.
    pub toffolis: u64,
    /// Logical qubits, Appendix C.1.
    pub logical_qubits: u64,
    /// What this estimate was and was not held to.
    pub table_check: &'static str,
    /// The formulas, constants and source.
    pub model: String,
}

impl Estimate {
    /// The same estimate in the block-encoding [`Cost`] shape, so the
    /// [`crate::qec`] and [`crate::factory`] layers apply unchanged.
    #[must_use]
    pub fn cost(&self) -> Cost {
        Cost {
            encoding: "first-quantized-plane-wave",
            toffolis_per_step: self.toffolis_per_step,
            steps: self.steps,
            toffolis: self.toffolis,
            logical_qubits: self.logical_qubits,
            rotation_bits: 0,
            model: self.model.clone(),
        }
    }
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("first_quantized.{field}"),
        message,
    }
}

fn check_system(system: &System) -> Result<()> {
    if system.electrons < 2 {
        return Err(invalid(
            "electrons",
            format!(
                "{} electrons; Eq. (126) divides lambda_V by 1 - 1/eta and the i != j test needs \
                 two",
                system.electrons
            ),
        ));
    }
    if system.nuclear_charge == 0 {
        return Err(invalid(
            "nuclear_charge",
            "a total nuclear charge of zero; Theorem 4 of Su et al. is stated with the nuclear \
             potential, and the U = 0 costing behind the paper's figures is not given as a formula"
                .into(),
        ));
    }
    if system.electrons >= 1 << 40 || system.nuclear_charge >= 1 << 40 {
        return Err(invalid(
            "electrons",
            "electron number or nuclear charge at or above 2^40".into(),
        ));
    }
    if !(system.volume.is_finite() && system.volume > 0.0) {
        return Err(invalid(
            "volume",
            format!("cell volume {} must be positive and finite", system.volume),
        ));
    }
    if !(MIN_MOMENTUM_BITS..=MAX_MOMENTUM_BITS).contains(&system.momentum_bits) {
        return Err(invalid(
            "momentum_bits",
            format!(
                "n_p = {}; this build sums the reciprocal lattice for \
                 {MIN_MOMENTUM_BITS}..={MAX_MOMENTUM_BITS} bits per component",
                system.momentum_bits
            ),
        ));
    }
    Ok(())
}

fn check_registers(system: &System, registers: &Registers, rotation_bits: u32) -> Result<()> {
    for (name, value) in [
        ("inequality_bits", registers.inequality_bits),
        ("position_bits", registers.position_bits),
        ("selection_bits", registers.selection_bits),
        ("rotation_bits", rotation_bits),
    ] {
        if !(1..=MAX_REGISTER_BITS).contains(&value) {
            return Err(invalid(
                name,
                format!("{value} bits; expected 1..={MAX_REGISTER_BITS}"),
            ));
        }
    }
    if registers.position_bits <= system.momentum_bits {
        return Err(invalid(
            "position_bits",
            format!(
                "n_R = {} is not above n_p = {}; the phasing cost 6 n_p n_R of Eq. (125) is the \
                 n_R > n_p case of Eq. (97)",
                registers.position_bits, system.momentum_bits
            ),
        ));
    }
    Ok(())
}

/// `counts[μ − 2][‖ν‖²]`: how many `ν ∈ G₀` lie in box `μ` at each squared
/// norm. Everything the lattice sums need, built once per cutoff.
struct Shells {
    counts: Vec<Vec<u64>>,
}

impl Shells {
    fn build(ctx: &Ctx, momentum_bits: u32) -> Result<Self> {
        let boxes = momentum_bits as usize;
        // Box μ holds max|ν_w| < 2^{μ−1}, so ‖ν‖² < 3·4^{μ−1}.
        let lengths: Vec<usize> = (0..boxes)
            .map(|k| 3 * (1_usize << (2 * (k + 1))) + 1)
            .collect();
        let bytes = 8 * lengths.iter().sum::<usize>() as u64;
        ctx.memory().check(bytes)?;
        let mut counts: Vec<Vec<u64>> = lengths.iter().map(|len| vec![0; *len]).collect();
        // G₀ components run over ±(N^{1/3} − 1) = ±(2^{n_p} − 2).
        let reach = (1_u64 << momentum_bits) - 2;
        for c in 1..=reach {
            ctx.check_cancelled()?;
            // μ = ⌊log₂ max⌋ + 2, Eq. (105); c is the largest component.
            let level = c.ilog2() as usize;
            for b in 0..=c {
                for a in 0..=b {
                    // Orderings of (a, b, c) times the sign choices of the
                    // nonzero components.
                    let orderings = if a == b && b == c {
                        1
                    } else if a == b || b == c {
                        3
                    } else {
                        6
                    };
                    let signs = 1_u64 << (u32::from(a != 0) + u32::from(b != 0) + 1);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "a squared norm below 3 * 4^MAX_MOMENTUM_BITS fits usize"
                    )]
                    let norm = (a * a + b * b + c * c) as usize;
                    counts[level][norm] += orderings * signs;
                }
            }
        }
        Ok(Self { counts })
    }

    fn sums(&self, momentum_bits: u32, inequality_bits: u32) -> LatticeSums {
        let (mut plain, mut prepared, mut success, mut inverse) = (0.0, 0.0, 0.0, 0.0);
        for (level, shell) in self.counts.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "level is below MAX_MOMENTUM_BITS"
            )]
            let mu = level as u32 + 2;
            // M 2^{2μ−4}: the scale of the ceiling in Eq. (123).
            let shift = inequality_bits + 2 * mu - 4;
            let scale = 2f64.powi(shift.cast_signed());
            for (norm, &count) in shell.iter().enumerate().skip(1) {
                if count == 0 {
                    continue;
                }
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "multiplicities and squared norms are far below 2^53; the ceiling \
                              is exact in u128 and rounded once on conversion"
                )]
                let (weight, norm_f, ceiling) = (
                    count as f64,
                    norm as f64,
                    (1_u128 << shift).div_ceil(norm as u128) as f64,
                );
                plain += weight / norm_f;
                inverse += weight / norm_f.sqrt();
                // ⌈M(2^{μ−2}/‖ν‖)²⌉/(M 2^{2μ−4}), Eq. (123).
                prepared += weight * ceiling / scale;
                // ⌈M(2^{μ−2}/‖ν‖)²⌉/(M 2^{2μ} 2^{n_p+2}), Eq. (128) with
                // n_μ = n_p + 1.
                success += weight * ceiling / scale / 2f64.powi((momentum_bits + 6).cast_signed());
            }
        }
        LatticeSums {
            lambda_nu: plain,
            lambda_nu_prepared: prepared,
            success_probability: success,
            inverse_norm_sum: inverse,
        }
    }
}

/// The reciprocal-lattice sums of Eqs. (25), (123), (128) and (133) for
/// `n_p = momentum_bits` and `M = 2^{inequality_bits}`.
///
/// # Errors
/// [`QError::InvalidInput`] for widths outside the supported ranges;
/// [`QError::MemoryExceeded`] if the shell table does not fit the budget;
/// [`QError::Cancelled`] if `ctx` is cancelled.
pub fn lattice_sums(ctx: &Ctx, momentum_bits: u32, inequality_bits: u32) -> Result<LatticeSums> {
    if !(MIN_MOMENTUM_BITS..=MAX_MOMENTUM_BITS).contains(&momentum_bits) {
        return Err(invalid(
            "momentum_bits",
            format!("n_p = {momentum_bits} is outside {MIN_MOMENTUM_BITS}..={MAX_MOMENTUM_BITS}"),
        ));
    }
    if !(1..=MAX_REGISTER_BITS).contains(&inequality_bits) {
        return Err(invalid(
            "inequality_bits",
            format!("n_M = {inequality_bits} is outside 1..={MAX_REGISTER_BITS}"),
        ));
    }
    Ok(Shells::build(ctx, momentum_bits)?.sums(momentum_bits, inequality_bits))
}

/// `⌈log₂ x⌉` for a positive integer.
fn ceil_log2(x: u64) -> u64 {
    u64::from(u64::BITS - (x - 1).leading_zeros())
}

/// `Ps(n, b_r)`, Eqs. (59)–(60): the success probability of preparing an equal
/// superposition over `n` basis states with a `b_r`-bit ancilla rotation.
///
/// # Errors
/// [`QError::InvalidInput`] for `n = 0` or a rotation width outside
/// `1..=`[`MAX_REGISTER_BITS`].
pub fn equal_superposition_success(states: u64, rotation_bits: u32) -> Result<f64> {
    if states == 0 || states >= 1 << 50 {
        return Err(invalid(
            "states",
            format!("an equal superposition over {states} states"),
        ));
    }
    if !(1..=MAX_REGISTER_BITS).contains(&rotation_bits) {
        return Err(invalid(
            "rotation_bits",
            format!("b_r = {rotation_bits} is outside 1..={MAX_REGISTER_BITS}"),
        ));
    }
    #[expect(clippy::cast_precision_loss, reason = "state counts are below 2^50")]
    let (n, padded) = (states as f64, (1_u64 << ceil_log2(states)) as f64);
    let quantum = 2f64.powi(rotation_bits.cast_signed());
    // Eq. (60): θ = (2π/2^{b_r}) round((2^{b_r}/2π) arcsin √(2^{⌈log n⌉}/4n)).
    let theta = std::f64::consts::TAU / quantum
        * (quantum / std::f64::consts::TAU * (padded / (4.0 * n)).sqrt().asin()).round();
    // Eq. (59).
    let first = 1.0 + (2.0 - 4.0 * n / padded) * theta.sin().powi(2);
    Ok(n / padded * (first * first + (2.0 * theta).sin().powi(2)))
}

/// `Er(x) = min_k (2^k + ⌈2^{−k} x⌉)`, Eq. (91): the Toffolis of erasing a
/// QROM over `x` values.
#[must_use]
pub fn erasure_cost(values: u64) -> u64 {
    (0..u64::BITS - 1)
        .map(|k| (1_u64 << k).saturating_add(values.div_ceil(1 << k)))
        .min()
        .unwrap_or(u64::MAX)
}

/// Eq. (125): the Toffolis of one step of the qubitized walk, in the order
/// the theorem prints them.
///
/// # Errors
/// As [`run`] for a system or widths outside the stated domain.
pub fn step_toffolis(system: &System, registers: &Registers, rotation_bits: u32) -> Result<u64> {
    check_system(system)?;
    check_registers(system, registers, rotation_bits)?;
    let eta = system.electrons;
    let zeta = system.nuclear_charge;
    let n_p = u64::from(system.momentum_bits);
    let n_m = u64::from(registers.inequality_bits);
    let n_r = u64::from(registers.position_bits);
    let n_t = u64::from(registers.selection_bits);
    let b_r = u64::from(rotation_bits);
    let n_eta = ceil_log2(eta);
    let n_eta_zeta = ceil_log2(eta + 2 * zeta);
    let a = if registers.amplified { 3 } else { 1 };
    // Signed, because the first terms are differences that are negative for
    // the smallest widths; the total is checked below.
    let signed = |x: u64| i128::from(x);
    let terms = [
        // Selecting between T, U and V: 2(n_T + 4n_ηζ + 2b_r − 12), Eq. (61).
        2 * (signed(n_t) + 4 * signed(n_eta_zeta) + 2 * signed(b_r) - 12),
        // Equal superpositions over i and j: 14n_η + 8b_r − 36, Eq. (62).
        14 * signed(n_eta) + 8 * signed(b_r) - 36,
        // The 1/‖ν‖ state and its inverse, a[3n_p² + 15n_p − 7 + 4n_M(n_p + 1)],
        // Eq. (90).
        a * (3 * signed(n_p * n_p) + 15 * signed(n_p) - 7 + 4 * signed(n_m * (n_p + 1))),
        // QROM for the nuclear positions and its erasure: λ_ζ + Er(λ_ζ), Eq. (92).
        signed(zeta) + signed(erasure_cost(zeta)),
        // The w, r, s registers of T: 2(2n_p + 2b_r − 7), Eq. (70).
        2 * (2 * signed(n_p) + 2 * signed(b_r) - 7),
        // Controlled swaps of the momentum registers: 12ηn_p, Eq. (72) without
        // its 4η − 8.
        12 * signed(eta * n_p),
        // SEL for T: 5(n_p − 1) + 2, Eq. (73).
        5 * (signed(n_p) - 1) + 2,
        // Adding and subtracting ν: 24n_p, Eq. (93).
        24 * signed(n_p),
        // Phasing by −e^{−ik_ν·R_ℓ}: 6n_p n_R, Eq. (97).
        6 * signed(n_p * n_r),
        // Selecting T, U, V and flagging success: 18.
        18,
        // The reflection: n_ηζ + 2n_η + 6n_p + n_M + 16, Eq. (98).
        signed(n_eta_zeta) + 2 * signed(n_eta) + 6 * signed(n_p) + signed(n_m) + 16,
    ];
    let total: i128 = terms.iter().sum();
    u64::try_from(total).map_err(|_| QError::Numeric {
        operation: "first-quantized cost".into(),
        message: format!("Eq. (125) came out as {total}, which is not a count"),
    })
}

/// Appendix C.1: every qubit the qubitization holds, items 1–16.
fn logical_qubits(system: &System, registers: &Registers, steps: u64) -> u64 {
    let eta = system.electrons;
    let n_p = u64::from(system.momentum_bits);
    let n_m = u64::from(registers.inequality_bits);
    let n_r = u64::from(registers.position_bits);
    let n_t = u64::from(registers.selection_bits);
    let n_eta = ceil_log2(eta);
    let n_eta_zeta = ceil_log2(eta + 2 * system.nuclear_charge);
    let control = ceil_log2(steps.max(2));
    // 1: the momenta, 3ηn_p.
    3 * eta * n_p
        // 2: ⌈log 𝒩⌉ control qubits and ⌈log 𝒩⌉ − 1 temporaries.
        + 2 * control - 1
        // 3: the phase-gradient state, max(n_R + 1, n_T).
        + (n_r + 1).max(n_t)
        // 4: the catalytic |T⟩ state. 5: the qubit selecting T.
        + 1 + 1
        // 6: n_ηζ + 3 for selecting between U and V. 7: three selection qubits.
        + n_eta_zeta + 3 + 3
        // 8: 2n_η + 5 for the superpositions over i and j.
        + 2 * n_eta + 5
        // 9(a)–(h): the superposition over ν.
        + 3 * (n_p + 1) + n_p + n_m + (3 * n_p + 2) + (2 * n_p + 1)
        + (3 * n_p * n_p + n_p + 1 + 4 * n_m * (n_p + 1)) + 1 + 2
        // 10: four qubits for the three-state superposition. 11: r and s, 2n_p.
        + 4 + 2 * n_p
        // 12, 14, 15: "the maximum of the 5n_R − 4 qubits used in items 14 and
        // 15 and the 5n_p + 1 temporary qubits used in 12".
        + (5 * n_r - 4).max(5 * n_p + 1)
        // 13: six overflow qubits. 16: one qubit making SEL self-inverse.
        + 6 + 1
}

/// Everything about one choice of widths except the model string.
struct Evaluation {
    registers: Registers,
    sums: LatticeSums,
    lambda: f64,
    lambda_kinetic: f64,
    lambda_external: f64,
    lambda_electron: f64,
    equal: f64,
    errors: Errors,
    per_step: u64,
    steps: u64,
    toffolis: u64,
    qubits: u64,
}

/// What does not depend on the widths.
struct Fixed {
    system: System,
    precision: f64,
    rotation_bits: u32,
    equal: f64,
    lambda_kinetic: f64,
}

impl Fixed {
    fn new(settings: &Settings) -> Result<Self> {
        let system = settings.system;
        let eta = system.electrons;
        // Eq. (130): P_eq = Ps(3, 8) Ps(η + 2λ_ζ, b_r) Ps(η, b_r)².
        let over_electrons = equal_superposition_success(eta, settings.rotation_bits)?;
        let equal = equal_superposition_success(3, 8)?
            * equal_superposition_success(eta + 2 * system.nuclear_charge, settings.rotation_bits)?
            * over_electrons
            * over_electrons;
        #[expect(clippy::cast_precision_loss, reason = "eta is below 2^40")]
        let eta_f = eta as f64;
        // Eq. (71): λ′_T = 6ηπ² 2^{2(n_p−1)}/Ω^{2/3}.
        let lambda_kinetic = 6.0 * eta_f * std::f64::consts::PI.powi(2)
            / system.volume.powf(2.0 / 3.0)
            * 4f64.powi(system.momentum_bits.cast_signed() - 1);
        Ok(Self {
            system,
            precision: settings.precision,
            rotation_bits: settings.rotation_bits,
            equal,
            lambda_kinetic,
        })
    }

    /// `None` when the widths leave no room for phase estimation in Eq. (131).
    fn evaluate(&self, registers: Registers, sums: LatticeSums) -> Result<Option<Evaluation>> {
        let system = &self.system;
        #[expect(
            clippy::cast_precision_loss,
            reason = "electron numbers and charges are below 2^40"
        )]
        let (eta, zeta) = (system.electrons as f64, system.nuclear_charge as f64);
        let n_p = system.momentum_bits;
        let cell = system.volume.cbrt();
        // Eqs. (25) and (124): λ_U¹ = ηλ_ζ λ_ν¹/(πΩ^{1/3}),
        // λ_V¹ = η(η − 1) λ_ν¹/(2πΩ^{1/3}).
        let lambda_external = eta * zeta / (std::f64::consts::PI * cell) * sums.lambda_nu_prepared;
        let lambda_electron =
            eta * (eta - 1.0) / (std::f64::consts::TAU * cell) * sums.lambda_nu_prepared;
        // Eq. (129): p_ν^amp = sin²(3 arcsin √p_ν).
        let success = if registers.amplified {
            (3.0 * sums.success_probability.sqrt().asin()).sin().powi(2)
        } else {
            sums.success_probability
        };
        // Eqs. (126)–(127).
        let lambda = (self.lambda_kinetic + lambda_external + lambda_electron)
            .max((lambda_external + lambda_electron / (1.0 - 1.0 / eta)) / success)
            / self.equal;
        // Eq. (132).
        let preparation = 2.0 * eta
            / (2f64.powi(registers.inequality_bits.cast_signed()) * std::f64::consts::PI * cell)
            * (eta - 1.0 + 2.0 * zeta)
            * (7.0 * 2f64.powi(n_p.cast_signed() + 1)
                - 9.0 * f64::from(n_p)
                - 11.0
                - 3.0 * 2f64.powi(-n_p.cast_signed()));
        // Eq. (133).
        let position = eta * zeta / (2f64.powi(registers.position_bits.cast_signed()) * cell)
            * sums.inverse_norm_sum;
        // Eq. (134).
        let selection =
            std::f64::consts::PI * lambda / 2f64.powi(registers.selection_bits.cast_signed());
        let rest = preparation + position + selection;
        if rest.is_nan() || rest >= self.precision {
            return Ok(None);
        }
        // Eq. (131).
        let phase_estimation = (self.precision * self.precision - rest * rest).sqrt();
        // Eq. (C1).
        let raw_steps = (std::f64::consts::PI * lambda / (2.0 * phase_estimation)).ceil();
        if !raw_steps.is_finite() || raw_steps >= 2f64.powi(62) {
            return Ok(None);
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "finite, positive and below 2^62 on the line above"
        )]
        let steps = raw_steps.max(1.0) as u64;
        let per_step = step_toffolis(system, &registers, self.rotation_bits)?;
        let Some(toffolis) = per_step.checked_mul(steps) else {
            return Ok(None);
        };
        Ok(Some(Evaluation {
            registers,
            sums,
            lambda,
            lambda_kinetic: self.lambda_kinetic,
            lambda_external,
            lambda_electron,
            equal: self.equal,
            errors: Errors {
                preparation,
                position,
                selection,
                phase_estimation,
            },
            per_step,
            steps,
            toffolis,
            qubits: logical_qubits(system, &registers, steps),
        }))
    }
}

/// The widths minimising the Toffoli count; ties go to fewer qubits, then to
/// the earlier candidate in a fixed order, so the choice is reproducible.
fn search(ctx: &Ctx, fixed: &Fixed, shells: &Shells) -> Result<Option<Evaluation>> {
    let n_p = fixed.system.momentum_bits;
    let mut best: Option<Evaluation> = None;
    for inequality_bits in 1..=MAX_REGISTER_BITS {
        ctx.check_cancelled()?;
        let sums = shells.sums(n_p, inequality_bits);
        for amplified in [false, true] {
            for position_bits in n_p + 1..=MAX_REGISTER_BITS {
                for selection_bits in 1..=MAX_REGISTER_BITS {
                    let registers = Registers {
                        inequality_bits,
                        position_bits,
                        selection_bits,
                        amplified,
                    };
                    let Some(candidate) = fixed.evaluate(registers, sums)? else {
                        continue;
                    };
                    let better = best.as_ref().is_none_or(|b| {
                        (candidate.toffolis, candidate.qubits) < (b.toffolis, b.qubits)
                    });
                    if better {
                        best = Some(candidate);
                    }
                }
            }
        }
    }
    Ok(best)
}

/// Estimate qubitized phase estimation of a first-quantized plane-wave
/// Hamiltonian to RMS error `settings.precision`.
///
/// # Errors
/// [`QError::InvalidInput`] for a system, precision or width outside the
/// theorem's stated domain, or widths whose errors already exceed the
/// precision; [`QError::Unsupported`] if no widths up to
/// [`MAX_REGISTER_BITS`] meet it; [`QError::MemoryExceeded`] and
/// [`QError::Cancelled`] from `ctx`.
pub fn run(ctx: &Ctx, settings: &Settings) -> Result<Estimate> {
    let system = settings.system;
    check_system(&system)?;
    if !(settings.precision.is_finite() && settings.precision > 0.0) {
        return Err(invalid(
            "precision",
            format!(
                "precision {} must be positive and finite",
                settings.precision
            ),
        ));
    }
    if let Some(registers) = &settings.registers {
        check_registers(&system, registers, settings.rotation_bits)?;
    }
    let fixed = Fixed::new(settings)?;
    let shells = Shells::build(ctx, system.momentum_bits)?;
    let evaluation = match settings.registers {
        Some(registers) => fixed
            .evaluate(
                registers,
                shells.sums(system.momentum_bits, registers.inequality_bits),
            )?
            .ok_or_else(|| {
                invalid(
                    "registers",
                    format!(
                        "with n_M = {}, n_R = {}, n_T = {} the errors eps_M + eps_R + eps_T \
                         already reach the precision {} (Eq. (131)), or the step count leaves \
                         the range this build holds",
                        registers.inequality_bits,
                        registers.position_bits,
                        registers.selection_bits,
                        settings.precision
                    ),
                )
            })?,
        None => search(ctx, &fixed, &shells)?.ok_or_else(|| QError::Unsupported {
            what: format!(
                "a first-quantized estimate at precision {} Ha",
                settings.precision
            ),
            hint: Some(format!(
                "no register widths up to {MAX_REGISTER_BITS} bits satisfy Eq. (131) of Su et al.; \
                 the precision is tighter than this build's widths can meet"
            )),
        })?,
    };
    Ok(report(settings, &evaluation))
}

fn report(settings: &Settings, e: &Evaluation) -> Estimate {
    let system = settings.system;
    let r = e.registers;
    let swap_iteration_toffolis = 4 * system.electrons - 8;
    let model = format!(
        "first-quantized plane-wave qubitization after Su, Berry, Wiebe, Rubin and Babbush, PRX \
         Quantum 2, 040332 (2021), arXiv:2105.12767v3, Theorem 4: eta = {eta} electrons, \
         lambda_zeta = {zeta}, Omega = {omega} bohr^3, n_p = {n_p} (N = {n} plane waves), \
         eps = {eps} Ha. lambda = max[lambda'_T + lambda_U + lambda_V, (lambda_U + \
         lambda_V/(1 - 1/eta))/p]/P_eq = {lambda:.6} Ha with lambda'_T = {lt:.6} (Eq. (71)), \
         lambda_U = {lu:.6}, lambda_V = {lv:.6} (Eqs. (25), (123)-(124), alpha = 1), p_nu = \
         {p:.6} (Eq. (128), n_mu = n_p + 1){amp}, P_eq = {peq:.6} (Eq. (130), b_r = {b_r}). \
         Widths n_M = {n_m}, n_R = {n_r}, n_T = {n_t} {chosen}; errors eps_M = {em:.3e}, eps_R = \
         {er:.3e}, eps_T = {et:.3e}, eps_pha = {ep:.3e} Ha (Eqs. (131)-(134)). One step is \
         {per_step} Toffolis by Eq. (125) as printed; Table II and Eq. (72) carry a further \
         4 eta - 8 = {swap} for the unary iteration of the controlled swaps, NOT included. \
         steps = ceil(pi lambda/(2 eps_pha)) = {steps} (Eq. (C1)). Logical qubits by Appendix \
         C.1, items 1-16, excluding magic-state factories and routing. {TABLE_UNVERIFIED}.",
        eta = system.electrons,
        zeta = system.nuclear_charge,
        omega = system.volume,
        n_p = system.momentum_bits,
        n = system.plane_waves(),
        eps = settings.precision,
        lambda = e.lambda,
        lt = e.lambda_kinetic,
        lu = e.lambda_external,
        lv = e.lambda_electron,
        p = e.sums.success_probability,
        amp = if r.amplified {
            ", amplified to sin^2(3 arcsin sqrt(p_nu)) with a = 3 (Eq. (129))"
        } else {
            ", not amplified (a = 1)"
        },
        peq = e.equal,
        b_r = settings.rotation_bits,
        n_m = r.inequality_bits,
        n_r = r.position_bits,
        n_t = r.selection_bits,
        chosen = if settings.registers.is_some() {
            "as given"
        } else {
            "chosen to minimise the Toffoli count over every width up to the supported maximum"
        },
        em = e.errors.preparation,
        er = e.errors.position,
        et = e.errors.selection,
        ep = e.errors.phase_estimation,
        per_step = e.per_step,
        swap = swap_iteration_toffolis,
        steps = e.steps,
    );
    Estimate {
        plane_waves: system.plane_waves(),
        system_qubits: 3 * system.electrons * u64::from(system.momentum_bits),
        lambda: e.lambda,
        lambda_kinetic: e.lambda_kinetic,
        lambda_external: e.lambda_external,
        lambda_electron: e.lambda_electron,
        sums: e.sums,
        equal_superposition_success: e.equal,
        registers: r,
        errors: e.errors,
        toffolis_per_step: e.per_step,
        swap_iteration_toffolis,
        steps: e.steps,
        toffolis: e.toffolis,
        logical_qubits: e.qubits,
        table_check: TABLE_UNVERIFIED,
        model,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_erasure_cost_is_the_minimum_over_every_power_of_two() {
        // Er(46) = min(1 + 46, 2 + 23, 4 + 12, 8 + 6, 16 + 3, ...) = 14.
        assert_eq!(erasure_cost(46), 14);
        assert_eq!(erasure_cost(72), 17);
        assert_eq!(erasure_cost(1), 2);
        for x in 1..2000_u64 {
            let brute = (0..20)
                .map(|k| (1 << k) + x.div_ceil(1 << k))
                .min()
                .unwrap();
            assert_eq!(erasure_cost(x), brute);
        }
    }

    #[test]
    fn a_power_of_two_is_prepared_with_certainty_and_the_rest_nearly_so() {
        // With n = 2^k Eq. (59) is cos²2θ + sin²2θ for any θ.
        for k in 0..12 {
            let p = equal_superposition_success(1 << k, 8).unwrap();
            assert!((p - 1.0).abs() < 1e-12, "n = 2^{k}: {p}");
        }
        // "usually above 0.999 for b_r = 7", below Eq. (58): usually, not
        // always — Ps(3, 7) is 0.99896. Every n is above 0.998 at seven bits
        // and above 0.999 at eight; none exceeds one.
        let mut above = 0;
        for n in 3..400_u64 {
            let seven = equal_superposition_success(n, 7).unwrap();
            let eight = equal_superposition_success(n, 8).unwrap();
            assert!(
                seven > 0.998 && seven <= 1.0 + 1e-12,
                "Ps({n}, 7) = {seven}"
            );
            assert!(
                eight > 0.999 && eight <= 1.0 + 1e-12,
                "Ps({n}, 8) = {eight}"
            );
            above += u32::from(seven > 0.999);
        }
        assert!(above > 350, "{above} of 397 above 0.999 at seven bits");
        assert!((equal_superposition_success(3, 7).unwrap() - 0.998_957_58).abs() < 1e-8);
    }

    #[test]
    fn the_shell_table_counts_every_point_of_the_cube_once() {
        let ctx = Ctx::new();
        for n_p in 2..=5_u32 {
            let shells = Shells::build(&ctx, n_p).unwrap();
            let side = 2 * ((1_u64 << n_p) - 2) + 1;
            let total: u64 = shells.counts.iter().flatten().sum();
            assert_eq!(total, side * side * side - 1, "n_p = {n_p}");
        }
    }
}
