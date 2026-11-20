//! The Toffoli count and logical qubits of a specific block encoding.
//!
//! [`crate::estimate`] reports the *query* count, `π·λ/(2ε)`, which is a
//! statement about phase estimation and true of any qubitization circuit. What
//! a published resource table reports is the *Toffoli* count, which is the
//! query count times the cost of one step of the walk operator — and that cost
//! is a property of one particular circuit, with a dozen constants each. This
//! module holds the SF/DF arithmetic; [`thc`] adds the nonorthogonal THC circuit.
//! All three cost models are transcribed rather than reconstructed from memory.
//!
//! # The sources, and what was transcribed from where
//!
//! The circuits are the **single factorization** (SF) of Berry, Gidney, Motta,
//! McClean and Babbush (2019) and the **double factorization** (DF) of von
//! Burg, Low, Häner, Steiger, Reiher, Roetteler and Troyer (2021). Both were
//! re-derived, corrected and costed step by step in Appendices B and C of Lee,
//! Berry, Gidney, Huggins, McClean, Wiebe and Babbush (2021) — the SF cost is
//! that paper's Eqs. (B16) and (B17), the DF cost its Eqs. (C39) and (C40) —
//! and those appendices are what the authors implemented in OpenFermion's
//! `resource_estimates` package (`sf/compute_cost_sf.py`,
//! `df/compute_cost_df.py`, `utils.py`; Apache-2.0). That implementation is
//! the transcription source for the arithmetic below: every term in
//! [`SingleFactorization::cost`] and [`DoubleFactorization::cost`] is one line
//! of it, in its order, under its name, and the QROM sub-costs are its `QR`,
//! `QR2` and `QI`.
//!
//! The one-norms are from the same appendices. Both encodings act on the
//! Hamiltonian with its two-body part written as a sum of squared one-body
//! operators, which moves a piece of the two-body term into the one-body one:
//! Eq. (B4), with Eq. (3) for `T`, gives
//!
//! ```text
//! T′_pq = h_pq − ½ Σ_r (pr|rq) + Σ_r (pq|rr)
//! ```
//!
//! and then `λ_SF = Σ_pq |T′_pq| + ¼ Σ_l (Σ_pq |W^l_pq|)²` over the Cholesky
//! vectors `W^l`, while `λ_DF` takes the Schatten norm of `T′` (the one-norm of
//! its eigenvalues, since the DF circuit rotates into the eigenbasis) and
//! `¼ Σ_l (Σ_m |f^l_m|)²` over the eigenvalues each vector keeps. The second
//! factorization's truncation rule is Eq. (C41): the `m`-th eigenvector of
//! `W^l` is discarded when `(Σ_p |f^l_p|)·|f^l_m|` falls below the threshold.
//!
//! # What was checked
//!
//! The tests hold the two published FeMoCo estimates — Table III of Lee et
//! al., for the Reiher and the Li active spaces, SF and DF — to the Toffoli,
//! from the inputs the paper states. That is four numbers. A transcription
//! can be right at four points and wrong elsewhere, so a second test holds
//! sixty-four further cases, over spin-orbital counts from 4 to 236 and ranks
//! from 47 to 597, against values produced by running the OpenFermion
//! arithmetic itself; they agree to the Toffoli and the qubit.
//!
//! # Two deliberate departures, both named
//!
//! **The rotation-precision search excludes an overshooting rotation.** Both
//! circuits prepare an equal superposition by one ancilla rotation followed by
//! amplitude amplification, and the number of bits for that rotation, `b_r`,
//! is chosen by minimizing `steps·(1/sin²(3·arcsin(c)) − 1) + 4·b_r` over
//! `b_r`, where `c` is the amplitude the `b_r`-bit rotation actually reaches.
//! The reference evaluates that with complex `arccos` and `arcsin` and takes
//! the real part. Where the reached amplitude exceeds one — a rotation quantized
//! so coarsely it overshoots — the continued expression is *negative*, and a
//! negative cost wins the minimization, so the reference picks one bit of
//! precision for small ranks. Under the continuation the expression is
//! identically `3c − 4c³` in every case, so the arithmetic here is real and the
//! overshooting entries are excluded as outside the formula's domain. On every
//! published and fixture case no entry is excluded and the two agree exactly;
//! the cases where they differ are the small ranks a small molecule produces,
//! and there the reference's answer is the one nobody would defend.
//!
//! **The QROM with fewer entries than output bits.** The optimal
//! space–time trade for a QROM over `L` entries of `M` bits minimizes
//! `L/2^k + M(2^k − 1)` over integer `k ≥ 0`. The reference restricts `k` to
//! the floor and ceiling of the continuous optimum and exits when that optimum
//! is negative, which is every case with `L < M` — every small molecule. The
//! integer minimizer is then `k = 0`, and that is what this code returns, from
//! the same function; on every case the reference accepts the two agree.
//!
//! Neither departure changes a number the papers or the reference produce.
//! Both are here so a two-orbital molecule gets a cost instead of an exit.

pub mod alias;
pub mod allocation;
pub mod df_allocation;
pub mod df_precision;
pub mod df_rotation;
pub mod givens;
pub mod joint_allocation;
pub mod sf_precision;
mod spectral_mean_field;
mod spectral_operator;
pub mod spectral_transport;
pub mod thc;
pub mod uniform;
pub mod uniform_cost;
pub mod uniform_encoding;
pub mod uniform_nested;
pub use thc::TensorHypercontraction;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

/// Bits for the coefficient (keep-probability) register, `ℵ`.
///
/// Ten, which Lee et al. used for every method in their Table III ("We used
/// 10 bits for state preparation"); von Burg et al. chose it by
/// `⌈2.5 + log₂(10λ/ε)⌉`. A field of [`Inputs`] with this default, printed in
/// every model string, rather than a literal.
pub const DEFAULT_COEFFICIENT_BITS: u32 = 10;

/// Bits for the Givens-rotation angles of the double factorization, `β`.
///
/// Sixteen, the value Lee et al. used for the Reiher Hamiltonian (twenty for
/// the Li one). It sets the DF circuit's rotation cost, `4N(β − 2)` per step,
/// and the rotation-angle QROM's output width, so it is a field of
/// [`DoubleFactorization`] with this default, printed in the model string.
pub const DEFAULT_ROTATION_BITS: u32 = 16;

/// Supported register-width ceiling for job-level cost controls. This bounded
/// interface does not certify a finite-precision Hamiltonian or gate synthesis.
pub const MAX_PRECISION_BITS: u32 = 64;

/// Omission carried by factorized resource reports, independently of QPE's
/// requested phase precision. A named coefficient-only bound does not close
/// the remaining preparation/synthesis error budget.
pub const FINITE_PRECISION_OMISSION: &str = "finite coefficient and rotation precision: reported coefficient bounds cover only their named models; remaining encoding/synthesis energy errors are not bounded; QPE precision alone does not certify them";

/// Resolved job-level register widths for the existing native cost formulas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionSettings {
    /// Keep-probability width `ℵ` for SF, DF and THC, 1–64 bits.
    pub coefficient_bits: u32,
    /// DF/THC Givens-angle width `β`, 3–64 bits.
    pub rotation_bits: u32,
}

impl Default for PrecisionSettings {
    fn default() -> Self {
        Self {
            coefficient_bits: DEFAULT_COEFFICIENT_BITS,
            rotation_bits: DEFAULT_ROTATION_BITS,
        }
    }
}

impl PrecisionSettings {
    /// Validate the supported job-control domain, without claiming accuracy.
    ///
    /// # Errors
    /// Returns `INVALID_INPUT` for a width outside the supported interval.
    pub fn validate(self) -> Result<Self> {
        for (name, value, minimum) in [
            ("coefficient_bits", self.coefficient_bits, 1),
            ("rotation_bits", self.rotation_bits, 3),
        ] {
            if !(minimum..=MAX_PRECISION_BITS).contains(&value) {
                return Err(QError::InvalidInput {
                    field: format!("encoding.{name}"),
                    message: format!("expected {minimum}..={MAX_PRECISION_BITS} bits; got {value}"),
                });
            }
        }
        Ok(self)
    }
}

/// The step-count guess the rotation-precision search starts from.
///
/// The search needs the number of walk steps to weigh amplification failures
/// against rotation bits, and the number of walk steps depends on the cost of
/// a step. The reference resolves that in two passes: once from this guess,
/// once from the step cost the first pass produced. [`BlockEncoding::cost`]
/// runs both.
const INITIAL_STEPS: f64 = 20_000.0;

/// Bits of precision the search over `b_r` considers, `1..=20`.
const ROTATION_BIT_SEARCH: u32 = 20;

/// Bits for the rotation preparing the second register of the double
/// factorization, "entered manually because it is a typical value" in the
/// reference; Lee et al. say seven "can typically be taken".
const SECOND_ROTATION_BITS: f64 = 7.0;

/// The largest `k` tried for each register of a two-register QROM, `1..=16`.
const QROM_SPLIT_SEARCH: u32 = 16;

/// What a block encoding's cost depends on beyond the encoding itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Inputs {
    /// Spin orbitals, `N`; two per spatial orbital.
    pub spin_orbitals: usize,
    /// The one-norm the encoding's walk operator normalizes by — [`lambda_single`]
    /// or [`lambda_double`], or [`thc::analyze`]'s THC normalization, not the
    /// plain [`crate::hamiltonian::lambda`].
    pub lambda: f64,
    /// Target energy precision, `ε`, in Hartree.
    pub precision: f64,
    /// Coefficient-register bits, `ℵ`. See [`DEFAULT_COEFFICIENT_BITS`].
    pub coefficient_bits: u32,
}

/// The logical cost of phase estimation with one block encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct Cost {
    /// The encoding's name.
    pub encoding: &'static str,
    /// Toffolis per step of the walk operator.
    pub toffolis_per_step: u64,
    /// Walk steps, `⌈π·λ/(2ε)⌉`.
    pub steps: u64,
    /// Toffolis for the whole computation, `steps × toffolis_per_step`.
    pub toffolis: u64,
    /// Logical qubits: system, control, every ancilla the circuit holds.
    pub logical_qubits: u64,
    /// First-register angle width, `b_r`: searched by the legacy path, explicitly
    /// declared by `uniform_cost` (unused when its root needs Hadamards only).
    pub rotation_bits: u32,
    /// The formulas, constants and sources that produced these numbers.
    pub model: String,
}

/// A block encoding whose per-step cost is published.
pub trait BlockEncoding {
    /// Name, for the result.
    fn name(&self) -> &'static str;

    /// The logical cost of phase estimation with this encoding.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for inputs outside the formulas'
    /// domain: an odd or zero spin-orbital count, a non-positive one-norm or
    /// precision, a zero rank.
    fn cost(&self, inputs: &Inputs) -> Result<Cost>;
}

/// The single factorization of Berry et al. (2019), costed by Eqs. (B16)
/// and (B17) of Lee et al. (2021).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleFactorization {
    /// Vectors in the factorization, `L`: the Cholesky rank.
    pub rank: usize,
}

/// The double factorization of von Burg et al. (2021), costed by Eqs. (C39)
/// and (C40) of Lee et al. (2021).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoubleFactorization {
    /// Vectors with at least one eigenvector kept, `L`.
    pub rank: usize,
    /// Eigenvectors kept over every vector, `Ξ`.
    pub eigenvectors: usize,
    /// Rotation-angle bits, `β`. See [`DEFAULT_ROTATION_BITS`].
    pub rotation_bits: u32,
}

impl BlockEncoding for SingleFactorization {
    fn name(&self) -> &'static str {
        "single-factorization"
    }

    fn cost(&self, inputs: &Inputs) -> Result<Cost> {
        check_inputs(inputs, self.rank, "single factorization")?;
        let first = single_factorization_pass(self.rank, inputs, INITIAL_STEPS, None);
        let second = single_factorization_pass(self.rank, inputs, first.step_cost, None);
        second.into_cost(
            self.name(),
            inputs,
            format!(
                "single factorization (Berry et al. 2019) costed by Eqs. (B16)-(B17) of Lee et \
                 al. 2021 as implemented in OpenFermion resource_estimates: L = {} vectors, \
                 aleph = {} coefficient bits, b_r = {} rotation bits chosen by the two-pass \
                 search from {} steps; lambda_SF = sum|T'| + 1/4 sum_l (sum|W^l|)^2 = {:.6} Ha",
                self.rank,
                inputs.coefficient_bits,
                second.rotation_bits,
                INITIAL_STEPS,
                inputs.lambda
            ),
        )
    }
}

impl BlockEncoding for DoubleFactorization {
    fn name(&self) -> &'static str {
        "double-factorization"
    }

    fn cost(&self, inputs: &Inputs) -> Result<Cost> {
        check_inputs(inputs, self.rank, "double factorization")?;
        if self.eigenvectors == 0 {
            return Err(QError::InvalidInput {
                field: "encoding.eigenvectors".into(),
                message: "a double factorization with no eigenvectors encodes nothing".into(),
            });
        }
        if self.rotation_bits < 3 {
            return Err(QError::InvalidInput {
                field: "encoding.rotation_bits".into(),
                message: format!(
                    "{} rotation bits; the controlled-rotation cost 4N(beta - 2) needs at least 3",
                    self.rotation_bits
                ),
            });
        }
        let first = double_factorization_pass(self, inputs, INITIAL_STEPS, None);
        let second = double_factorization_pass(self, inputs, first.step_cost, None);
        second.into_cost(
            self.name(),
            inputs,
            format!(
                "double factorization (von Burg et al. 2021) costed by Eqs. (C39)-(C40) of Lee \
                 et al. 2021 as implemented in OpenFermion resource_estimates: L = {} vectors, \
                 Xi = {} eigenvectors, aleph = {} coefficient bits, beta = {} rotation bits, \
                 b_r = {} chosen by the two-pass search from {} steps; lambda_DF = \
                 sum|eig(T')| + 1/4 sum_l (sum_m |f^l_m|)^2 = {:.6} Ha",
                self.rank,
                self.eigenvectors,
                inputs.coefficient_bits,
                self.rotation_bits,
                second.rotation_bits,
                INITIAL_STEPS,
                inputs.lambda
            ),
        )
    }
}

fn check_inputs(inputs: &Inputs, rank: usize, what: &str) -> Result<()> {
    if inputs.spin_orbitals < 4 || !inputs.spin_orbitals.is_multiple_of(2) {
        return Err(QError::InvalidInput {
            field: "encoding.spin_orbitals".into(),
            message: format!(
                "{} spin orbitals; the {what} circuits index N/2 spatial orbitals with a \
                 register of ceil(log2(N/2)) qubits, so N must be even and at least four",
                inputs.spin_orbitals
            ),
        });
    }
    if !(inputs.lambda.is_finite() && inputs.lambda > 0.0) {
        return Err(QError::InvalidInput {
            field: "encoding.lambda".into(),
            message: format!("one-norm {} must be positive and finite", inputs.lambda),
        });
    }
    if !(inputs.precision.is_finite() && inputs.precision > 0.0) {
        return Err(QError::InvalidInput {
            field: "encoding.precision".into(),
            message: format!("precision {} must be positive and finite", inputs.precision),
        });
    }
    if rank == 0 {
        return Err(QError::InvalidInput {
            field: "encoding.rank".into(),
            message: format!("a {what} of rank zero encodes nothing"),
        });
    }
    if inputs.coefficient_bits == 0 {
        return Err(QError::InvalidInput {
            field: "encoding.coefficient_bits".into(),
            message: "the coefficient register needs at least one bit".into(),
        });
    }
    Ok(())
}

/// One pass of a cost formula, in the floating-point integers the reference
/// works in; converted once at the end.
#[derive(Clone, Copy)]
struct Pass {
    step_cost: f64,
    qubits: f64,
    rotation_bits: u32,
}

impl Pass {
    fn into_cost(self, encoding: &'static str, inputs: &Inputs, model: String) -> Result<Cost> {
        let steps = walk_steps(inputs);
        let total = self.step_cost * steps;
        Ok(Cost {
            encoding,
            toffolis_per_step: integer(self.step_cost, "toffolis per step")?,
            steps: integer(steps, "walk steps")?,
            toffolis: integer(total, "toffolis")?,
            logical_qubits: integer(self.qubits, "logical qubits")?,
            rotation_bits: self.rotation_bits,
            model,
        })
    }
}

/// `⌈π·λ/(2ε)⌉`, the walk steps both circuits take.
fn walk_steps(inputs: &Inputs) -> f64 {
    let numerator = std::f64::consts::PI * inputs.lambda;
    let denominator = 2.0 * inputs.precision;
    let ratio = if numerator.is_finite() && denominator.is_finite() {
        numerator / denominator
    } else {
        // Preserve legacy arithmetic where it is representable. For extreme
        // finite inputs, avoid inf/inf or a spurious zero from 2*epsilon.
        (inputs.lambda / inputs.precision) * std::f64::consts::FRAC_PI_2
    };
    // Inputs are strictly positive: even an underflowed ratio needs one step.
    ratio.ceil().max(1.0)
}

/// A count that must be an integer and must fit, or the transcription has
/// drifted from the arithmetic it copies.
fn integer(value: f64, what: &str) -> Result<u64> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value >= 2f64.powi(63) {
        return Err(QError::Numeric {
            operation: "encoding cost".into(),
            message: format!("{what} came out as {value}, which is not a count"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite, non-negative, integral and below 2^63 on the line above"
    )]
    Ok(value as u64)
}

/// `⌈log₂ x⌉`, as the reference writes it.
fn bits(x: f64) -> f64 {
    x.log2().ceil()
}

/// The power of two dividing `m` — `η`, the trailing zeros of `L + 1`.
fn trailing_power_of_two(m: u64) -> f64 {
    if m == 0 {
        0.0
    } else {
        f64::from(m.trailing_zeros())
    }
}

/// Eqs. (B16)–(B17): the single-factorization step, with the reference's
/// variable names in the comments so the two can be read side by side.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts far below 2^53, the reference's own floating-point integers"
)]
fn single_factorization_pass(
    rank: usize,
    inputs: &Inputs,
    steps: f64,
    uniform: Option<uniform_encoding::AngleBits>,
) -> Pass {
    let n = inputs.spin_orbitals as f64;
    let n_half = (inputs.spin_orbitals / 2) as f64;
    let l = rank as f64;
    let chi = f64::from(inputs.coefficient_bits);

    // eta, nL, nN.
    let eta = trailing_power_of_two(rank as u64 + 1);
    let n_l = bits(l + 1.0);
    let n_n = bits(n_half);

    // The first register's rotation bits, from the step count.
    let br = uniform.map_or_else(
        || rotation_bits((l + 1.0) / 2f64.powf(eta), n_l, steps),
        |widths| widths.root,
    );

    // cost1a: the equal superposition on the first register, and its inverse.
    let cost1a = if uniform.is_some() && (rank + 1).is_power_of_two() {
        0.0 // Exact Hadamards; no ancilla rotations or inequality test.
    } else {
        2.0 * (3.0 * n_l - 3.0 * eta + 2.0 * f64::from(br) - 9.0)
    };
    // bL and cost1b: the first register's QROM and its inverse.
    let b_l = n_l + chi + 2.0;
    let cost1b = qrom(l + 1.0, b_l).1 + qrom_inverse(l + 1.0).1;
    // cost1cd: inequality test and controlled swap, both ways.
    let cost1cd = 2.0 * (chi + n_l + 1.0);

    // nprime: entries of the p, q register, N^2/8 + N/4 in integer arithmetic.
    let nprime = if uniform.is_some() {
        // Native physical layout: no separate floors for odd spatial counts.
        n_half * (n_half + 1.0) / 2.0
    } else {
        ((inputs.spin_orbitals * inputs.spin_orbitals) / 8 + inputs.spin_orbitals / 4) as f64
    };
    // The p, q register's rotation bits. The reference searches these from a
    // fixed 20000 steps, not from `steps`; kept as it is.
    let br_pq = uniform.map_or_else(
        || rotation_bits(nprime, 2.0 * n_n, INITIAL_STEPS),
        |widths| widths.conditional,
    );
    // cost2a, cost2b: the equal superposition on p and q, and the contiguous
    // register.
    let cost2a = 4.0 * (6.0 * n_n + 2.0 * f64::from(br_pq) - 7.0);
    let cost2b = 4.0 * (n_n * n_n + n_n - 1.0);
    // n1, n2, bp, cost2c: the two state-preparation QROMs and their inverses.
    let n1 = (l + 1.0) * nprime;
    let n2 = l * nprime;
    let bp = 2.0 * n_n + chi + 2.0;
    let (kp1, kp2, first_qrom) = qrom_two(l + 1.0, nprime, bp);
    let cost2c = first_qrom + qrom_inverse(n1).1 + qrom_two(l, nprime, bp).2 + qrom_inverse(n2).1;
    // cost2de: inequality test and controlled swap for alias sampling.
    let cost2de = 4.0 * (chi + 2.0 * n_n);
    // cost3: swapping p and q for symmetry, done and inverted twice.
    let cost3 = 4.0 * n_n;
    // cost4: SELECT, twice.
    let cost4 = 4.0 * n - 8.0;
    // cost6: the reflection on the second register.
    let cost6 = 2.0 * n_n + chi + 3.0;
    // cost7: the extra Toffoli checking l != 0 on the second pass.
    let cost7 = 1.0;
    // cost9: the reflection for the walk step.
    let cost9 = n_l + 2.0 * n_n + 2.0 * chi + 2.0;
    // cost10: control for phase estimation and its iteration.
    let cost10 = 2.0;

    let step_cost = cost1a
        + cost1b
        + cost1cd
        + cost2a
        + cost2b
        + cost2c
        + cost2de
        + cost3
        + cost4
        + cost6
        + cost7
        + cost9
        + cost10;

    // Eq. (B17): the qubits, ac1 through ac9.
    let iters = walk_steps(inputs);
    let ac1 = if uniform.is_some() {
        (2.0 * bits(iters) - 1.0).max(0.0)
    } else {
        2.0 * bits(iters) - 1.0
    };
    let ac2 = n;
    let ac3 = n_l + 2.0;
    let ac4 = n_l + 2.0 * chi + 3.0;
    let ac5 = 2.0 * n_n + 2.0;
    let ac6 = bits(nprime);
    let ac7 = chi;
    let ac8 = f64::from(if uniform.is_some() && !(rank + 1).is_power_of_two() {
        br_pq.max(br)
    } else {
        br_pq
    });
    let ac9 = kp1 * kp2 * bp + register(l + 1.0, kp1) + register(nprime, kp2);
    let qubits = ac1 + ac2 + ac3 + ac4 + ac5 + ac6 + ac7 + ac8 + ac9;

    Pass {
        step_cost,
        qubits,
        rotation_bits: br,
    }
}

/// Eqs. (C39)–(C40): the double-factorization step.
#[expect(
    clippy::cast_precision_loss,
    reason = "counts far below 2^53, the reference's own floating-point integers"
)]
fn double_factorization_pass(
    encoding: &DoubleFactorization,
    inputs: &Inputs,
    steps: f64,
    uniform: Option<uniform_encoding::AngleBits>,
) -> Pass {
    let n = inputs.spin_orbitals as f64;
    let n_half = (inputs.spin_orbitals / 2) as f64;
    let l = encoding.rank as f64;
    let l_xi = encoding.eigenvectors as f64;
    let chi = f64::from(inputs.coefficient_bits);
    let beta = f64::from(encoding.rotation_bits);
    // n * beta // 2 in the reference's integer arithmetic.
    let angle_bits = ((inputs.spin_orbitals * encoding.rotation_bits as usize) / 2) as f64;

    // nxi, nLxi, nL, eta.
    let n_xi = bits(n_half);
    let n_lxi = bits(l_xi + n_half);
    let n_l = bits(l + 1.0);
    let eta = trailing_power_of_two(encoding.rank as u64 + 1);

    let br_first = uniform.map_or_else(
        || rotation_bits((l + 1.0) / 2f64.powf(eta), n_l, steps),
        |widths| widths.root,
    );

    // Step 1: the first register.
    let cost1a = if uniform.is_some() && (encoding.rank + 1).is_power_of_two() {
        0.0
    } else {
        2.0 * (3.0 * n_l + 2.0 * f64::from(br_first) - 3.0 * eta - 9.0)
    };
    let bp1 = n_l + chi;
    let cost1b = qrom(l + 1.0, bp1).1 + qrom_inverse(l + 1.0).1;
    let cost1cd = 2.0 * (chi + n_l);
    let cost1 = cost1a + cost1b + cost1cd;

    // Step 2: the data for the second register's equal superposition, not
    // uncomputed, so the offset stays for the rotation QROM.
    let br_second = uniform.map_or(SECOND_ROTATION_BITS, |widths| f64::from(widths.conditional));
    let bo = n_xi + n_lxi + br_second + 1.0;
    let cost2 = qrom(l + 1.0, bo).1 + qrom_inverse(l + 1.0).1;

    // Step 3: state preparation on the second register, paid four times.
    let cost3a = 4.0 * (7.0 * n_xi + 2.0 * br_second - 6.0);
    let cost3b = 4.0 * (n_lxi - 1.0);
    let bp2 = n_xi + chi + 2.0;
    let cost3c = qrom(l_xi + n_half, bp2).1
        + qrom_inverse(l_xi + n_half).1
        + qrom(l_xi, bp2).1
        + qrom_inverse(l_xi).1;
    let cost3d = 4.0 * (n_xi + chi);
    let cost3 = cost3a + cost3b + cost3c + cost3d;

    // Step 4: the controlled rotations.
    let cost4ah = 4.0 * (n_lxi - 1.0);
    let (k1_power, angle_qrom) = qrom(l_xi + n_half, angle_bits);
    let cost4bg = angle_qrom
        + qrom_inverse(l_xi + n_half).1
        + qrom(l_xi, angle_bits).1
        + qrom_inverse(l_xi).1;
    let cost4cf = 2.0 * n;
    let cost4df = 4.0 * n * (beta - 2.0);
    let cost4e = 3.0;
    let cost4 = cost4ah + cost4bg + cost4cf + cost4df + cost4e;

    // Steps 6, 9, 10: reflections and the phase-estimation control.
    let cost6 = n_xi + chi + 2.0;
    let cost9 = n_l + n_xi + chi + 1.0;
    let cost10 = 2.0;

    let step_cost = cost1 + cost2 + cost3 + cost4 + cost6 + cost9 + cost10;

    // Eq. (C40): the qubits.
    let iters = walk_steps(inputs);
    let k1 = 2f64.powf(k1_power);
    let ac1 = bits(iters + 1.0) * 2.0 - 1.0;
    let ac2 = n;
    let ac3 = n_l + 2.0;
    let ac4 = n_l + chi * 2.0 + 1.0;
    let ac5 = bo;
    let ac6 = n_xi + 2.0;
    let ac8 = bp2;
    let ac9 = chi + 1.0;
    // k1 * n * beta // 2, in that order.
    let ac10 = ((k1 * n * beta) / 2.0).floor();
    let ac11 = uniform.map_or(beta, |widths| {
        let active_root = if (encoding.rank + 1).is_power_of_two() {
            0
        } else {
            widths.root
        };
        f64::from(
            encoding
                .rotation_bits
                .max(widths.conditional)
                .max(active_root),
        )
    });
    let ac12 = 1.0;
    let ac13 = 1.0;
    let qubits = ac1 + ac2 + ac3 + ac4 + ac5 + ac6 + ac8 + ac9 + ac10 + ac11 + ac12 + ac13;

    Pass {
        step_cost,
        qubits,
        rotation_bits: br_first,
    }
}

/// Qubits addressing `count` entries split `k` ways, `⌈log₂(count/k)⌉`,
/// floored at zero: a register cannot have a negative width, which the raw
/// expression gives when the split exceeds the count.
fn register(count: f64, split: f64) -> f64 {
    bits(count / split).max(0.0)
}

/// The rotation precision `b_r` for preparing an equal superposition over
/// `count` entries (after the power of two is taken out) on a register of
/// `register_bits` qubits, by amplitude amplification over `steps` walk steps.
///
/// Minimizes `steps·(1/sin²(3·arcsin c) − 1) + 4·b_r` over `b_r`, where `c`
/// is the amplitude a `b_r`-bit rotation reaches; see the module docs for the
/// real form of the reference's continued expression and for the excluded
/// entries.
fn rotation_bits(count: f64, register_bits: f64, steps: f64) -> u32 {
    // The amplitude the rotation aims at, as the reference states it.
    let target = 2f64.powf(register_bits) / count.sqrt() / 2.0;
    let mut best: Option<(f64, u32)> = None;
    for p in 1..=ROTATION_BIT_SEARCH {
        let quantum = 2f64.powi(p.cast_signed());
        // cos(v·2π/2^p) with v the angle rounded to p bits — for a target
        // above one, arccos is imaginary and the cosine becomes a cosh.
        let reached = if target <= 1.0 {
            let v = (quantum / std::f64::consts::TAU * target.acos()).round_ties_even();
            (v * std::f64::consts::TAU / quantum).cos()
        } else {
            let v = (quantum / std::f64::consts::TAU * target.acosh()).round_ties_even();
            (v * std::f64::consts::TAU / quantum).cosh()
        };
        let amplitude = reached * count.sqrt() / 2f64.powf(register_bits);
        if amplitude > 1.0 {
            // An overshooting rotation: the formula's continuation is negative
            // here and would win. Outside its domain, so excluded.
            continue;
        }
        // sin(3·arcsin c) = 3c − 4c³.
        let amplified = 3.0 * amplitude - 4.0 * amplitude.powi(3);
        let cost = steps * (1.0 / (amplified * amplified) - 1.0) + 4.0 * f64::from(p);
        // Strictly less, so a tie keeps the smaller bit count — the
        // reference's argmin.
        if best.is_none_or(|(value, _)| cost < value) {
            best = Some((cost, p));
        }
    }
    // Every entry excluded cannot happen: the reached amplitude tends to
    // one half as the bits grow, which is inside the domain.
    best.map_or(ROTATION_BIT_SEARCH, |(_, p)| p)
}

/// The QROM over `entries` outputs of `width` bits: `(k, cost)` with `k` the
/// power of two the entries are split by and the cost `⌈L/2^k + M(2^k − 1)⌉`
/// at the integer `k ≥ 0` minimizing it. The reference's `QR`.
fn qrom(entries: f64, width: f64) -> (f64, f64) {
    let value = |k: f64| entries / 2f64.powf(k) + width * (2f64.powf(k) - 1.0);
    let optimum = 0.5 * (entries / width).log2();
    let candidates = if optimum >= 0.0 {
        [optimum.floor(), optimum.ceil()]
    } else {
        // Fewer entries than output bits: the minimizer over k ≥ 0 is k = 0.
        [0.0, 0.0]
    };
    let k = if value(candidates[0]) <= value(candidates[1]) {
        candidates[0]
    } else {
        candidates[1]
    };
    (k, value(k).ceil())
}

/// The QROM over two registers of `first` and `second` entries, `width`
/// bits out: `(2^k₁, 2^k₂, cost)`. The reference's `QR2`, searched in its
/// order with its strict comparison, because the split it lands on sets an
/// ancilla count.
fn qrom_two(first: f64, second: f64, width: f64) -> (f64, f64, f64) {
    let mut best = (0.0, 0.0, f64::INFINITY);
    for k1 in 1..=QROM_SPLIT_SEARCH {
        for k2 in 1..=QROM_SPLIT_SEARCH {
            let (p1, p2) = (2f64.powi(k1.cast_signed()), 2f64.powi(k2.cast_signed()));
            let value = (first / p1).ceil() * (second / p2).ceil() + width * (p1 * p2 - 1.0);
            if value < best.2 {
                best = (p1, p2, value);
            }
        }
    }
    best
}

/// The inverse QROM over `entries`: `(k, cost)` with cost `⌈L/2^k + 2^k⌉`.
/// The reference's `QI`.
fn qrom_inverse(entries: f64) -> (f64, f64) {
    let value = |k: f64| entries / 2f64.powf(k) + 2f64.powf(k);
    let optimum = 0.5 * entries.log2();
    let candidates = [optimum.floor().max(0.0), optimum.ceil().max(0.0)];
    let k = if value(candidates[0]) <= value(candidates[1]) {
        candidates[0]
    } else {
        candidates[1]
    };
    (k, value(k).ceil())
}

// ---------------------------------------------------------------------------
// The one-norms and the second factorization.
// ---------------------------------------------------------------------------

/// The one-norm a factorized encoding normalizes by, in its two parts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncodingLambda {
    /// The one-body part: `Σ|T′_pq|` for the single factorization, the
    /// Schatten norm `Σ|eig(T′)|` for DF and THC.
    pub one_body: f64,
    /// The two-body part: `¼ Σ_l (Σ|coefficients of vector l|)²` for SF/DF,
    /// or `½ Σ_mu,nu |Z_tilde_mu,nu|` for nonorthogonal THC.
    pub two_body: f64,
}

impl EncodingLambda {
    /// The total, which the walk operator normalizes by.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.one_body + self.two_body
    }
}

/// `T′_pq = h_pq − ½ Σ_r (pr|rq) + Σ_r (pq|rr)`, Eq. (B4) of Lee et al. with
/// Eq. (3): the one-body operator once the two-body term is written as a sum
/// of squares. `two_body` is `(pq|rs)` over spatial orbitals, flat and `n⁴`.
///
/// # Errors
/// Returns [`QError::Numeric`] if the arrays disagree about the orbital count.
pub fn corrected_one_body(one_body: &Matrix<f64>, two_body: &[f64]) -> Result<Matrix<f64>> {
    let n = one_body.rows();
    if one_body.cols() != n || two_body.len() != n.pow(4) {
        return Err(QError::Numeric {
            operation: "corrected one-body".into(),
            message: format!(
                "a {}x{} one-body matrix against {} two-body integrals",
                one_body.rows(),
                one_body.cols(),
                two_body.len()
            ),
        });
    }
    let at = |p: usize, q: usize, r: usize, s: usize| two_body[((p * n + q) * n + r) * n + s];
    let mut out = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            let mut exchange = 0.0;
            let mut coulomb = 0.0;
            for r in 0..n {
                exchange += at(p, r, r, q);
                coulomb += at(p, q, r, r);
            }
            out.set(p, q, one_body.get(p, q) - 0.5 * exchange + coulomb);
        }
    }
    Ok(out)
}

/// `T′` from the factorization alone: `Σ_r (pr|rq) = Σ_P (W^P W^P)_pq` and
/// `Σ_r (pq|rr) = Σ_P W^P_pq · tr(W^P)`, so the corrected operator needs no
/// `n⁴` array when the vectors are what the estimate is made over. Equal to
/// [`corrected_one_body`] on the reconstructed array to rounding.
///
/// # Errors
/// Returns [`QError::Numeric`] if a vector's shape disagrees with `h`.
pub fn corrected_one_body_from_vectors(
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<Matrix<f64>> {
    corrected_vectors_impl(None, one_body, vectors)
}

/// Context-aware form of [`corrected_one_body_from_vectors`], with identical
/// accumulation order. Checks cancellation between factors and matrix rows;
/// output allocation is admitted and caller-owned after return.
///
/// # Errors
/// Propagates shape, cancellation and memory failures.
pub fn corrected_one_body_from_vectors_with_ctx(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<Matrix<f64>> {
    ctx.check_cancelled()?;
    let bytes = (one_body.rows() as u64)
        .saturating_mul(one_body.cols() as u64)
        .saturating_mul(8);
    ctx.memory().check(bytes)?;
    let _output = Reservation::new(ctx, bytes)?;
    corrected_vectors_impl(Some(ctx), one_body, vectors)
}

fn corrected_vectors_impl(
    ctx: Option<&Ctx>,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<Matrix<f64>> {
    let n = one_body.rows();
    if one_body.cols() != n {
        return Err(QError::Numeric {
            operation: "corrected one-body".into(),
            message: format!("a {}x{} one-body matrix", one_body.rows(), one_body.cols()),
        });
    }
    let mut out = one_body.clone();
    for (index, w) in vectors.iter().enumerate() {
        if let Some(ctx) = ctx {
            ctx.check_cancelled()?;
        }
        if w.rows() != n || w.cols() != n {
            return Err(shape_mismatch(index, w, n));
        }
        let trace: f64 = (0..n).map(|r| w.get(r, r)).sum();
        for p in 0..n {
            if let Some(ctx) = ctx {
                ctx.check_cancelled()?;
            }
            for q in 0..n {
                let exchange: f64 = (0..n).map(|r| w.get(p, r) * w.get(r, q)).sum();
                out.set(p, q, out.get(p, q) - 0.5 * exchange + w.get(p, q) * trace);
            }
        }
    }
    Ok(out)
}

/// `λ_SF`: `Σ|T′_pq| + ¼ Σ_l (Σ_pq |W^l_pq|)²` over the vectors of the
/// factorization `(pq|rs) ≈ Σ_l W^l_pq W^l_rs`, in the orbital basis.
///
/// # Errors
/// Returns [`QError::Numeric`] if a vector's shape disagrees with `T′`.
pub fn lambda_single(corrected: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Result<EncodingLambda> {
    let n = corrected.rows();
    let mut one_body = 0.0;
    for p in 0..n {
        for q in 0..n {
            one_body += corrected.get(p, q).abs();
        }
    }
    let mut two_body = 0.0;
    for (index, vector) in vectors.iter().enumerate() {
        if vector.rows() != n || vector.cols() != n {
            return Err(shape_mismatch(index, vector, n));
        }
        let norm: f64 = vector.as_slice().iter().map(|w| w.abs()).sum();
        two_body += 0.25 * norm * norm;
    }
    Ok(EncodingLambda { one_body, two_body })
}

/// The second factorization: each vector's eigenvalues, truncated by Eq. (C41).
#[derive(Debug, Clone, PartialEq)]
pub struct DoubleFactors {
    /// Vectors with at least one eigenvector kept, `L`.
    pub rank: usize,
    /// Eigenvectors kept over every vector, `Ξ`.
    pub eigenvectors: usize,
    /// The kept eigenvalues of each vector, in the vectors' order; a vector
    /// that kept none has an empty entry.
    pub eigenvalues: Vec<Vec<f64>>,
    /// The threshold the truncation used.
    pub threshold: f64,
}

/// Reusable spectral representation of the truncated two-electron operator.
///
/// For each input factor, stores `W_l = U_l diag(f_l) U_l^T`, retaining only
/// the eigenpairs selected by the same rule as [`double_factorize`]. Empty
/// factors keep their input positions. Eigenvalues are ascending and rotations
/// use the native eigensolver's phase convention. No four-index array is stored.
///
/// This is a two-electron representation, not a complete electronic Hamiltonian:
/// the caller supplies the one-body operator and nuclear/core constants. In
/// particular, truncating these factors does not silently recompute the `T′`
/// supplied to [`lambda_double`]. The threshold is not an energy-error bound.
/// Workflow budgets process one such retained factor at a time, combining
/// reconstruction error with the one-body shift under their fixed-`T′` convention.
///
/// Storage is conservatively reserved at the untruncated size until drop;
/// cloning is deliberately unavailable so a reservation cannot be bypassed.
#[derive(Debug)]
pub struct DoubleFactorized<'a> {
    orbitals: usize,
    summary: DoubleFactors,
    rotations: Vec<Matrix<f64>>,
    _storage: Reservation<'a>,
}

impl<'a> DoubleFactorized<'a> {
    /// Carry this retained operator into source-by-target coefficients without
    /// refitting, pruning or treating the new columns as eigenvectors.
    /// Source weights remain borrowed; transformed columns stay charged until drop.
    /// One-body terms, constants and physical overlap checks remain caller-owned.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite maps, overflow, memory exhaustion and cancellation.
    pub fn transform<'ctx, 'source>(
        &'source self,
        ctx: &'ctx Ctx,
        coefficients: &Matrix<f64>,
    ) -> Result<spectral_transport::Transformed<'ctx, 'source>> {
        spectral_transport::new(ctx, self, coefficients)
    }

    fn kernel_workspace_bytes(&self) -> Result<u64> {
        spectral_operator::workspace_bytes(self.orbitals, self.orbitals).map(|v| v.0)
    }

    /// Retain eigenvalues and rotation columns from finite, same-sized,
    /// symmetric factors in one common spatial-orbital basis.
    ///
    /// Requires at least one nonempty square input matrix; zero-valued factors
    /// and thresholds which discard every eigenpair are valid zero operators.
    /// Construction admits the output plus a conservative eigensolver workspace
    /// before allocating. Large output storage remains charged until drop.
    ///
    /// # Errors
    /// Refuses invalid thresholds, dimensions, nonfinite/asymmetric inputs,
    /// nonfinite eigensolver output or truncation weights. Propagates memory,
    /// eigensolver and cancellation errors.
    pub fn from_vectors(ctx: &'a Ctx, vectors: &[Matrix<f64>], threshold: f64) -> Result<Self> {
        ctx.check_cancelled()?;
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(spectral_invalid("threshold must be finite and nonnegative"));
        }
        let n = vectors.first().map_or(0, Matrix::rows);
        if n == 0 {
            return Err(spectral_invalid(
                "expected at least one nonempty square factor",
            ));
        }
        for vector in vectors {
            ctx.check_cancelled()?;
            if vector.rows() != n || vector.cols() != n || !vector.all_finite() {
                return Err(spectral_invalid(
                    "expected finite square factors of the same size",
                ));
            }
            if !vector.is_symmetric(1e-9) {
                return Err(spectral_invalid("factors must be symmetric"));
            }
        }
        let storage_bytes = (vectors.len() as u64).saturating_mul(
            spectral_bytes(n, 1)
                .saturating_add((n as u64).saturating_mul(8))
                .saturating_add((size_of::<Matrix<f64>>() + size_of::<Vec<f64>>()) as u64),
        );
        let scratch_bytes = spectral_bytes(n, 8).saturating_add((n as u64).saturating_mul(32));
        ctx.memory()
            .check(storage_bytes.saturating_add(scratch_bytes))?;
        let storage = Reservation::new(ctx, storage_bytes)?;
        let _scratch = Reservation::new(ctx, scratch_bytes)?;
        let mut summary = DoubleFactors {
            rank: 0,
            eigenvectors: 0,
            eigenvalues: Vec::with_capacity(vectors.len()),
            threshold,
        };
        let mut rotations = Vec::with_capacity(vectors.len());
        for vector in vectors {
            ctx.check_cancelled()?;
            let (values, rotation) = eigh(ctx, vector)?;
            let norm: f64 = values.iter().map(|f| f.abs()).sum();
            if !norm.is_finite()
                || !rotation.all_finite()
                || values.iter().any(|f| !(norm * f.abs()).is_finite())
            {
                return Err(spectral_numeric(
                    "nonfinite eigensystem or truncation weight",
                ));
            }
            let kept: Vec<usize> = values
                .iter()
                .enumerate()
                .filter(|(_, f)| norm * f.abs() > threshold)
                .map(|(i, _)| i)
                .collect();
            let mut columns = Matrix::zeros(n, kept.len());
            for (out, &source) in kept.iter().enumerate() {
                for p in 0..n {
                    columns.set(p, out, rotation.get(p, source));
                }
            }
            summary.rank += usize::from(!kept.is_empty());
            summary.eigenvectors += kept.len();
            summary
                .eigenvalues
                .push(kept.iter().map(|&i| values[i]).collect());
            rotations.push(columns);
        }
        Ok(Self {
            orbitals: n,
            summary,
            rotations,
            _storage: storage,
        })
    }

    /// Spatial-orbital dimension, including when every factor is discarded.
    #[must_use]
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }

    /// Borrow the existing resource-cost view without duplicating storage.
    /// It can be passed directly to [`lambda_double`].
    #[must_use]
    pub fn summary(&self) -> &DoubleFactors {
        &self.summary
    }

    /// Retained eigenvectors as column-major `n × rank_l` matrices, in input
    /// factor order; columns correspond to [`DoubleFactors::eigenvalues`].
    #[must_use]
    pub fn rotations(&self) -> &[Matrix<f64>] {
        &self.rotations
    }

    /// Reconstruct one truncated factor, `U diag(f) Uᵀ`, not the `n⁴` tensor.
    /// Returned matrix memory is admission-checked; its lifetime is caller-owned.
    ///
    /// # Errors
    /// Refuses an out-of-range factor or nonfinite reconstruction; propagates
    /// memory and cancellation errors.
    pub fn reconstruct_factor(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        spectral_operator::reconstruct(
            ctx,
            self.orbitals,
            &self.rotations,
            &self.summary.eigenvalues,
            index,
        )
    }

    /// Contract Coulomb and exchange matrices directly in the retained bases.
    ///
    /// For any finite (not necessarily symmetric) density `P`, returns
    /// `J_pq = Σ_rs (pq|rs) P_rs` and `K_pq = Σ_rs (pr|qs) P_rs` for the
    /// reconstructed operator. No occupation or spin factors are inserted:
    /// a spin-summed RHF density uses `G = J − K/2`.
    ///
    /// With `D_l = U_lᵀ P U_l`, J uses `tr(diag(f_l) D_l)` and K uses
    /// `U_l diag(f_l) D_l diag(f_l) U_lᵀ`. Work is
    /// `O(Σ_l(n² rank_l + n rank_l²))`, with `O(n²)` scratch and output.
    /// Sums follow fixed input/column/index order. Output memory is checked,
    /// scratch is reserved during the call; returned matrices are caller-owned.
    ///
    /// # Errors
    /// Refuses invalid density dimensions/values or nonfinite arithmetic;
    /// propagates memory and cancellation errors.
    pub fn coulomb_exchange(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        spectral_operator::contract(
            ctx,
            self.orbitals,
            &self.rotations,
            &self.summary.eigenvalues,
            density,
        )
    }
}

fn spectral_bytes(n: usize, matrices: u64) -> u64 {
    (n as u64)
        .saturating_mul(n as u64)
        .saturating_mul(8)
        .saturating_mul(matrices)
}

fn spectral_invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.double_factorized".into(),
        message: message.into(),
    }
}

fn spectral_numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "double-factorized operator".into(),
        message: message.into(),
    }
}

/// Factorize each vector `W^l = Σ_m f^l_m u^l_m u^lᵀ_m` and keep the
/// eigenvectors with `(Σ_p |f^l_p|)·|f^l_m| > threshold`, Eq. (C41) of Lee
/// et al.
///
/// The reference stops at the first vector that keeps nothing, which assumes
/// the vectors come in decreasing order of size; a pivoted Cholesky
/// decomposition tends to but does not guarantee that, so every vector is
/// examined here. That can only keep more.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a negative or non-finite threshold,
/// and passes through a failed eigendecomposition.
pub fn double_factorize(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    threshold: f64,
) -> Result<DoubleFactors> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(QError::InvalidInput {
            field: "encoding.threshold".into(),
            message: format!("truncation threshold {threshold} must be non-negative and finite"),
        });
    }
    let mut eigenvalues = Vec::with_capacity(vectors.len());
    let mut rank = 0;
    let mut kept_total = 0;
    for vector in vectors {
        let (values, _) = eigh(ctx, vector)?;
        let norm: f64 = values.iter().map(|f| f.abs()).sum();
        let kept: Vec<f64> = values
            .into_iter()
            .filter(|f| norm * f.abs() > threshold)
            .collect();
        if !kept.is_empty() {
            rank += 1;
            kept_total += kept.len();
        }
        eigenvalues.push(kept);
    }
    Ok(DoubleFactors {
        rank,
        eigenvectors: kept_total,
        eigenvalues,
        threshold,
    })
}

/// `λ_DF`: the Schatten norm of `T′` plus `¼ Σ_l (Σ_m |f^l_m|)²` over the
/// kept eigenvalues.
///
/// # Errors
/// Passes through a failed eigendecomposition of `T′`.
pub fn lambda_double(
    ctx: &Ctx,
    corrected: &Matrix<f64>,
    factors: &DoubleFactors,
) -> Result<EncodingLambda> {
    let (values, _) = eigh(ctx, corrected)?;
    let one_body = values.iter().map(|e| e.abs()).sum();
    let two_body = factors
        .eigenvalues
        .iter()
        .map(|kept| {
            let norm: f64 = kept.iter().map(|f| f.abs()).sum();
            0.25 * norm * norm
        })
        .sum();
    Ok(EncodingLambda { one_body, two_body })
}

const ENERGY_OFFSET_CONVENTION: &str = "amplified-sf-df/1: \
E_total = lambda * encoded_eigenvalue + total; \
C(M)=sum_(pq,spin) M_pq a†_p a_q - tr(M) I; \
H_block=C(T-prime)+sum_l [C(W_l)^2/2 - s_l^2 I/4]; \
SF s_l=sum_pq |W_l,pq|, DF s_l=sum_m |f_l,m|; fixed T-prime; \
ideal real-arithmetic identity, not a compiled circuit or finite-precision certificate";

/// Restore molecular energies from the ideal amplified SF and DF operators.
/// Returns `[single, double]`, including a zero-rank DF representation.
///
/// Write O(M) = sum_(pq,spin) M_pq a†_p a_q and C(M) = O(M) - tr(M) I.
/// With fixed T-prime, H = C(T-prime) + sum_l C(W_l)^2/2 + c I,
/// c = tr(T-prime) - sum_l tr(W_l)^2/2 + E_nuc + E_core.
/// The costed amplification implements 2 A_l² - I, A_l=C(W_l)/s_l,
/// with weight s_l²/4; hence another +lambda_two_body restores its identity.
/// SF uses entrywise s_l, DF the retained eigenvalue one-norm. Zero factors
/// contribute zero without dividing by their norm. See Lee et al. (2021),
/// Appendix B, Eqs. (B3)–(B6) and the amplification paragraph after (B6),
/// <https://arxiv.org/abs/2011.03494>, and Appendix C's rotated equivalent.
///
/// `double` must describe the same factors in the same order and basis;
/// structural consistency is checked, not a second eigendecomposition. DF
/// traces use retained eigenvalues, invariant under exact orthogonal rotations.
/// Inputs and intermediate traces are ordinary f64, not interval enclosures.
/// No circuit, phase unwrapping or finite-register error certificate is produced.
/// Constant workspace, sequential deterministic reductions, cancellation per factor.
///
/// # Errors
/// Refuses malformed/nonfinite operators or summaries and nonfinite arithmetic.
pub fn energy_offsets(
    ctx: &Ctx,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    double: &DoubleFactors,
    nuclear_repulsion: qemicore_common::units::Energy,
    core_energy: qemicore_common::units::Energy,
) -> Result<[qemicore_common::schema::result::EncodingEnergyOffset; 2]> {
    use qemicore_common::schema::result::EncodingEnergyOffset;
    ctx.check_cancelled()?;
    let n = corrected.rows();
    let valid =
        |m: &Matrix<f64>| m.rows() == n && m.cols() == n && m.all_finite() && m.is_symmetric(1e-9);
    let nuclear_repulsion = nuclear_repulsion.as_hartree();
    let core_energy = core_energy.as_hartree();
    if n == 0
        || vectors.is_empty()
        || !valid(corrected)
        || !nuclear_repulsion.is_finite()
        || !core_energy.is_finite()
        || !double.threshold.is_finite()
        || double.threshold < 0.0
        || double.eigenvalues.len() != vectors.len()
        || double.rank != double.eigenvalues.iter().filter(|v| !v.is_empty()).count()
        || Some(double.eigenvectors)
            != double
                .eigenvalues
                .iter()
                .try_fold(0usize, |count, v| count.checked_add(v.len()))
    {
        return Err(offset_input());
    }
    let one_body_trace: f64 = (0..n).map(|p| corrected.get(p, p)).sum();
    let mut centering = [0.0; 2];
    let mut amplification = [0.0; 2];
    for (w, eigenvalues) in vectors.iter().zip(&double.eigenvalues) {
        ctx.check_cancelled()?;
        if !valid(w) || eigenvalues.len() > n || eigenvalues.iter().any(|v| !v.is_finite()) {
            return Err(offset_input());
        }
        let traces = [
            (0..n).map(|p| w.get(p, p)).sum::<f64>(),
            eigenvalues.iter().sum(),
        ];
        let norms = [
            w.as_slice().iter().map(|v| v.abs()).sum::<f64>(),
            eigenvalues.iter().map(|v| v.abs()).sum(),
        ];
        for k in 0..2 {
            centering[k] -= 0.5 * traces[k] * traces[k];
            amplification[k] += 0.25 * norms[k] * norms[k];
        }
    }
    let offsets = std::array::from_fn(|k| EncodingEnergyOffset {
        one_body_trace,
        factor_centering: centering[k],
        amplification: amplification[k],
        nuclear_repulsion,
        core_energy,
        total: one_body_trace + centering[k] + amplification[k] + nuclear_repulsion + core_energy,
        convention: ENERGY_OFFSET_CONVENTION.into(),
    });
    if offsets.iter().any(|o| {
        !o.total.is_finite()
            || !o.one_body_trace.is_finite()
            || !o.factor_centering.is_finite()
            || !o.amplification.is_finite()
    }) {
        return Err(QError::Numeric {
            operation: "encoding energy offset".into(),
            message: "nonfinite scalar restoration".into(),
        });
    }
    Ok(offsets)
}

fn offset_input() -> QError {
    QError::InvalidInput {
        field: "encoding.energy_offsets".into(),
        message: "requires matching finite symmetric operators, consistent spectral summaries and finite nuclear/core constants".into(),
    }
}

fn shape_mismatch(index: usize, vector: &Matrix<f64>, n: usize) -> QError {
    QError::Numeric {
        operation: "lambda".into(),
        message: format!(
            "factorization vector {index} is {}x{}; the one-body operator is {n}x{n}",
            vector.rows(),
            vector.cols()
        ),
    }
}

#[cfg(test)]
mod tests {
    fn spectral_fixture() -> Vec<Matrix<f64>> {
        // Analytic rotated eigenpairs, including negative and small eigenvalues.
        let u = Matrix::from_col_major(3, 3, vec![0.6, 0.8, 0.0, -0.8, 0.6, 0.0, 0.0, 0.0, 1.0])
            .unwrap();
        [[-0.4, 0.02, 0.8], [0.0; 3], [0.3, 0.3, 0.3]]
            .iter()
            .map(|f| {
                let mut w = Matrix::zeros(3, 3);
                for p in 0..3 {
                    for q in 0..3 {
                        w.set(
                            p,
                            q,
                            f.iter()
                                .enumerate()
                                .map(|(a, fa)| fa * u.get(p, a) * u.get(q, a))
                                .sum(),
                        );
                    }
                }
                w
            })
            .collect()
    }

    #[test]
    fn spectral_representation_preserves_costs_rotations_and_reconstruction() {
        let ctx = Ctx::new();
        let vectors = spectral_fixture();
        for threshold in [0.0, 0.025, 0.3, 2.0] {
            let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            let old = double_factorize(&ctx, &vectors, threshold).unwrap();
            assert_eq!(spectral.summary(), &old);
            assert_eq!(spectral.orbitals(), 3);
            let h = Matrix::identity(3);
            assert_eq!(
                lambda_double(&ctx, &h, spectral.summary()).unwrap(),
                lambda_double(&ctx, &h, &old).unwrap()
            );
            for (index, u) in spectral.rotations().iter().enumerate() {
                assert_eq!(u.cols(), old.eigenvalues[index].len());
                for a in 0..u.cols() {
                    let largest = (0..3)
                        .max_by(|&p, &q| u.get(p, a).abs().total_cmp(&u.get(q, a).abs()))
                        .unwrap();
                    assert!(u.get(largest, a) >= 0.0);
                    for b in 0..u.cols() {
                        let dot: f64 = (0..3).map(|p| u.get(p, a) * u.get(p, b)).sum();
                        assert!((dot - f64::from(a == b)).abs() < 1e-13);
                    }
                }
                let got = spectral.reconstruct_factor(&ctx, index).unwrap();
                if threshold == 0.0 {
                    for (a, b) in got.as_slice().iter().zip(vectors[index].as_slice()) {
                        assert!((a - b).abs() < 1e-13);
                    }
                }
            }
            let repeated = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            assert_eq!(spectral.rotations(), repeated.rotations());
        }
        // A factor that keeps nothing must not stop examination of later ones.
        let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, 0.025).unwrap();
        assert_eq!(spectral.summary().rank, 2);
        assert_eq!(spectral.summary().eigenvectors, 5);
        let got = spectral.reconstruct_factor(&ctx, 0).unwrap();
        // The discarded +0.02 eigenpair has direction (-0.8, 0.6, 0).
        let discarded = [-0.8, 0.6, 0.0];
        for p in 0..3 {
            for q in 0..3 {
                assert!(
                    (vectors[0].get(p, q) - got.get(p, q) - 0.02 * discarded[p] * discarded[q])
                        .abs()
                        < 1e-13
                );
            }
        }
    }

    #[test]
    fn spectral_contractions_match_independent_four_index_sums() {
        let ctx = Ctx::new();
        let vectors = spectral_fixture();
        for threshold in [0.0, 0.025, 2.0] {
            let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            let reconstructed: Vec<_> = (0..vectors.len())
                .map(|i| spectral.reconstruct_factor(&ctx, i).unwrap())
                .collect();
            // General, symmetric and antisymmetric densities exercise both
            // exchange index orderings and forbid an implicit symmetry shortcut.
            for mode in 0..3 {
                let mut density = Matrix::zeros(3, 3);
                for p in 0..3 {
                    for q in 0..3 {
                        let value = match mode {
                            0 => 0.1 * (p + 2 * q) as f64 - 0.2,
                            1 => 0.1 * (p + q) as f64 - 0.2,
                            _ => 0.1 * (p as f64 - q as f64),
                        };
                        density.set(p, q, value);
                    }
                }
                let (j, k) = spectral.coulomb_exchange(&ctx, &density).unwrap();
                for p in 0..3 {
                    for q in 0..3 {
                        let (mut expected_j, mut expected_k) = (0.0, 0.0);
                        for r in 0..3 {
                            for s in 0..3 {
                                for w in &reconstructed {
                                    expected_j += w.get(p, q) * w.get(r, s) * density.get(r, s);
                                    expected_k += w.get(p, r) * w.get(q, s) * density.get(r, s);
                                }
                            }
                        }
                        assert!((j.get(p, q) - expected_j).abs() < 1e-13);
                        assert!((k.get(p, q) - expected_k).abs() < 1e-13);
                    }
                }
            }
        }
    }

    #[test]
    fn spectral_threshold_equality_and_large_dimension_need_no_four_index_array() {
        let ctx = Ctx::new().with_memory_limit(1 << 20);
        let n: usize = 40; // Exercises the native QL eigensolver as well as Jacobi.
        assert!(spectral_bytes(n, (n * n) as u64) > ctx.memory().limit());
        let mut w = Matrix::zeros(n, n);
        w.set(0, 0, -0.5);
        w.set(1, 1, 0.25);
        // norm = 0.75; +0.25 is exactly at the discard boundary.
        let spectral = DoubleFactorized::from_vectors(&ctx, &[w], 0.1875).unwrap();
        assert_eq!(spectral.summary().eigenvectors, 1);
        assert_eq!(spectral.summary().eigenvalues, [vec![-0.5]]);
        let (j, k) = spectral
            .coulomb_exchange(&ctx, &Matrix::identity(n))
            .unwrap();
        for p in 0..n {
            for q in 0..n {
                let expected = if p == 0 && q == 0 { 0.25 } else { 0.0 };
                assert!((j.get(p, q) - expected).abs() < 1e-14);
                assert!((k.get(p, q) - expected).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn spectral_domain_cancellation_and_memory_are_enforced() {
        let ctx = Ctx::new();
        let vectors = spectral_fixture();
        for threshold in [-1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                DoubleFactorized::from_vectors(&ctx, &vectors, threshold)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut asymmetric = Matrix::identity(3);
        asymmetric.set(0, 1, 0.1);
        let mut nonfinite = Matrix::identity(3);
        nonfinite.set(0, 0, f64::NAN);
        for bad in [
            vec![],
            vec![Matrix::zeros(0, 0)],
            vec![Matrix::zeros(2, 3)],
            vec![Matrix::identity(3), Matrix::identity(2)],
            vec![asymmetric],
            vec![nonfinite.clone()],
        ] {
            assert_eq!(
                DoubleFactorized::from_vectors(&ctx, &bad, 0.0)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
        for bad in [Matrix::identity(2), nonfinite] {
            assert_eq!(
                spectral.coulomb_exchange(&ctx, &bad).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
        assert_eq!(
            spectral.reconstruct_factor(&ctx, 3).unwrap_err().code(),
            "INVALID_INPUT"
        );
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            DoubleFactorized::from_vectors(&tiny, &vectors, 0.0)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            spectral.reconstruct_factor(&tiny, 0).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(
            spectral
                .coulomb_exchange(&tiny, &Matrix::identity(3))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            DoubleFactorized::from_vectors(&ctx, &vectors, 0.0)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(
            spectral.reconstruct_factor(&ctx, 0).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(
            spectral
                .coulomb_exchange(&ctx, &Matrix::identity(3))
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    #[test]
    fn spectral_storage_stays_charged_and_releases_on_drop_or_failure() {
        let ctx = Ctx::new().with_memory_limit(8 << 20);
        // Diagonal input keeps this a cheap eigensolver test while making the
        // retained output exceed the accounting threshold.
        let vectors = vec![Matrix::identity(16); 512];
        {
            let spectral = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
            assert_eq!(spectral.summary().rank, 512);
            assert!(ctx.memory().used() >= 1 << 20);
        }
        assert_eq!(ctx.memory().used(), 0);
        let mut bad = vectors;
        // A finite matrix whose spectral truncation weight overflows.
        bad[511].set(0, 0, f64::MAX);
        assert_eq!(
            DoubleFactorized::from_vectors(&ctx, &bad, 0.0)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
        let mut huge = Matrix::identity(3);
        huge.set(0, 0, 1e100);
        let factors = [huge];
        let spectral = DoubleFactorized::from_vectors(&ctx, &factors, 0.0).unwrap();
        let mut density = Matrix::identity(3);
        density.set(0, 0, 1e200);
        assert_eq!(
            spectral
                .coulomb_exchange(&ctx, &density)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }

    #[test]
    fn job_precision_domain_is_bounded_and_costs_boundary_widths() {
        assert_eq!(
            PrecisionSettings::default().validate().unwrap(),
            PrecisionSettings::default()
        );
        for coefficient_bits in [1, DEFAULT_COEFFICIENT_BITS, MAX_PRECISION_BITS] {
            for rotation_bits in [3, DEFAULT_ROTATION_BITS, MAX_PRECISION_BITS] {
                let bits = PrecisionSettings {
                    coefficient_bits,
                    rotation_bits,
                }
                .validate()
                .unwrap();
                let inputs = Inputs {
                    spin_orbitals: 4,
                    lambda: 10.0,
                    precision: 0.0016,
                    coefficient_bits: bits.coefficient_bits,
                };
                let single = SingleFactorization { rank: 3 }.cost(&inputs).unwrap();
                let double = DoubleFactorization {
                    rank: 3,
                    eigenvectors: 6,
                    rotation_bits: bits.rotation_bits,
                }
                .cost(&inputs)
                .unwrap();
                for cost in [single, double] {
                    assert_eq!(cost.toffolis, cost.steps * cost.toffolis_per_step);
                    assert!(cost.logical_qubits > 4);
                }
            }
        }
        for bits in [
            PrecisionSettings {
                coefficient_bits: 0,
                ..PrecisionSettings::default()
            },
            PrecisionSettings {
                coefficient_bits: 65,
                ..PrecisionSettings::default()
            },
            PrecisionSettings {
                rotation_bits: 2,
                ..PrecisionSettings::default()
            },
            PrecisionSettings {
                rotation_bits: 65,
                ..PrecisionSettings::default()
            },
        ] {
            assert_eq!(bits.validate().unwrap_err().code(), "INVALID_INPUT");
        }
    }

    use super::*;

    fn inputs(n: usize, lambda: f64) -> Inputs {
        Inputs {
            spin_orbitals: n,
            lambda,
            precision: 1e-3,
            coefficient_bits: DEFAULT_COEFFICIENT_BITS,
        }
    }

    /// **The four published FeMoCo estimates, to the Toffoli.**
    ///
    /// Table III of Lee et al. (2021), from the inputs the paper states —
    /// `λ`, `L`, `Ξ` and `β` for the Reiher and the Li active spaces — and
    /// the exact integers the reference implementation asserts for them. The
    /// paper prints `6,404` logical qubits for the Li double factorization
    /// where the reference computes `6405`; the reference is what is
    /// transcribed, so the reference's figure is what is held.
    #[test]
    fn the_published_femoco_estimates_are_reproduced() {
        let reiher_sf = SingleFactorization { rank: 200 }
            .cost(&inputs(108, 4258.0))
            .expect("cost");
        assert_eq!(
            (
                reiher_sf.toffolis_per_step,
                reiher_sf.toffolis,
                reiher_sf.logical_qubits
            ),
            (14184, 94_868_988_984, 3320)
        );

        let li_sf = SingleFactorization { rank: 275 }
            .cost(&inputs(152, 3071.8))
            .expect("cost");
        assert_eq!(
            (
                li_sf.toffolis_per_step,
                li_sf.toffolis,
                li_sf.logical_qubits
            ),
            (24396, 117_714_920_508, 3628)
        );

        let reiher_df = DoubleFactorization {
            rank: 360,
            eigenvectors: 13031,
            rotation_bits: 16,
        }
        .cost(&inputs(108, 294.8))
        .expect("cost");
        assert_eq!(
            (
                reiher_df.toffolis_per_step,
                reiher_df.toffolis,
                reiher_df.logical_qubits
            ),
            (21753, 10_073_183_463, 3725)
        );

        let li_df = DoubleFactorization {
            rank: 394,
            eigenvectors: 20115,
            rotation_bits: 20,
        }
        .cost(&inputs(152, 1171.2))
        .expect("cost");
        assert_eq!(
            (
                li_df.toffolis_per_step,
                li_df.toffolis,
                li_df.logical_qubits
            ),
            (35011, 64_410_331_887, 6405)
        );
    }

    /// Sixty-four further cases against the reference's own arithmetic.
    ///
    /// Four published points pin four points. These rows were produced by
    /// running the OpenFermion cost functions over random spin-orbital
    /// counts, ranks, eigenvector counts, bit widths and precisions, keeping
    /// every case the reference completes without its rotation-bit search
    /// choosing a negative cost (see the module docs). Columns: encoding,
    /// `N`, `λ`, `ε`, `L`, `Ξ`, `ℵ`, `β`, Toffolis per step, Toffolis, qubits.
    #[test]
    fn sixty_four_reference_cases_agree_to_the_toffoli() {
        for (index, row) in REFERENCE.iter().enumerate() {
            let (kind, n, lambda, precision, rank, xi, chi, beta, step, total, qubits) = *row;
            let inputs = Inputs {
                spin_orbitals: n,
                lambda,
                precision,
                coefficient_bits: chi,
            };
            let cost = match kind {
                "sf" => SingleFactorization { rank }.cost(&inputs),
                _ => DoubleFactorization {
                    rank,
                    eigenvectors: xi,
                    rotation_bits: beta,
                }
                .cost(&inputs),
            }
            .expect("cost");
            assert_eq!(
                (cost.toffolis_per_step, cost.toffolis, cost.logical_qubits),
                (step, total, qubits),
                "row {index}: {row:?}"
            );
        }
    }

    #[rustfmt::skip]
    #[expect(
        clippy::unreadable_literal,
        reason = "generated rows, kept verbatim so they can be diffed against the generator's output"
    )]
    const REFERENCE: [(&str, usize, f64, f64, usize, usize, u32, u32, u64, u64, u64); 64] = [
    ("sf", 34, 1515.859, 0.0016, 478, 0, 6, 0, 6441, 9585444672, 1305),
    ("sf", 172, 2523.237, 0.0016, 153, 0, 13, 0, 21159, 52414715097, 4034),
    ("sf", 124, 3111.274, 0.0005, 597, 0, 12, 0, 28277, 276389464612, 6931),
    ("sf", 114, 3063.085, 0.001, 129, 0, 12, 0, 13027, 62679189041, 3587),
    ("sf", 128, 2549.444, 0.0005, 161, 0, 13, 0, 15796, 126515139740, 3736),
    ("sf", 170, 458.387, 0.0005, 384, 0, 6, 0, 28631, 41230529646, 5931),
    ("sf", 136, 2013.089, 0.001, 264, 0, 8, 0, 20527, 64909514631, 3348),
    ("sf", 120, 658.947, 0.0016, 524, 0, 6, 0, 23021, 14892745320, 5367),
    ("sf", 136, 2762.08, 0.0005, 116, 0, 12, 0, 14896, 129257522576, 3870),
    ("sf", 136, 1611.494, 0.0016, 281, 0, 12, 0, 22338, 35340525378, 3870),
    ("sf", 106, 2951.865, 0.0016, 523, 0, 11, 0, 22957, 66529087559, 3454),
    ("sf", 24, 993.407, 0.001, 435, 0, 7, 0, 4713, 7354358433, 1232),
    ("sf", 28, 4740.672, 0.0016, 108, 0, 9, 0, 2990, 13915890560, 761),
    ("sf", 50, 2606.309, 0.0016, 588, 0, 7, 0, 10603, 27130299014, 2613),
    ("sf", 42, 1255.745, 0.0005, 312, 0, 10, 0, 6997, 27603444880, 1583),
    ("sf", 164, 3148.481, 0.0005, 406, 0, 8, 0, 29451, 291307056495, 6450),
    ("sf", 114, 4201.004, 0.0005, 128, 0, 8, 0, 11932, 157476674608, 3065),
    ("sf", 4, 3650.216, 0.0005, 458, 0, 11, 0, 1302, 14930674584, 248),
    ("sf", 64, 938.329, 0.001, 152, 0, 11, 0, 7492, 11042638608, 1673),
    ("sf", 154, 3054.143, 0.0016, 487, 0, 9, 0, 30646, 91888905108, 6693),
    ("sf", 40, 3987.493, 0.0016, 68, 0, 8, 0, 3382, 13239559366, 805),
    ("sf", 160, 646.561, 0.0005, 517, 0, 9, 0, 32932, 66892532224, 6703),
    ("sf", 120, 2818.985, 0.001, 390, 0, 11, 0, 22369, 99051095188, 3466),
    ("sf", 164, 1859.248, 0.0016, 498, 0, 10, 0, 33665, 61449162145, 6962),
    ("sf", 144, 2895.694, 0.0005, 49, 0, 8, 0, 9995, 90925424545, 1816),
    ("sf", 42, 656.264, 0.0005, 47, 0, 7, 0, 2954, 6090306110, 764),
    ("sf", 154, 3885.802, 0.0005, 563, 0, 12, 0, 34484, 420967154272, 7477),
    ("sf", 28, 2875.19, 0.001, 70, 0, 7, 0, 2403, 10852760214, 420),
    ("sf", 30, 3599.022, 0.001, 188, 0, 9, 0, 3836, 21686177716, 759),
    ("sf", 158, 1136.67, 0.0016, 148, 0, 6, 0, 17273, 19275355252, 3103),
    ("sf", 138, 919.334, 0.0016, 516, 0, 10, 0, 29096, 26260740280, 6938),
    ("sf", 170, 1978.625, 0.0016, 377, 0, 9, 0, 30026, 58325835286, 6708),
    ("df", 226, 3878.653, 0.0005, 375, 12505, 11, 12, 27788, 338600892624, 5824),
    ("df", 16, 27.321, 0.0005, 180, 3599, 8, 20, 5903, 506666296, 796),
    ("df", 34, 1515.859, 0.0016, 478, 6532, 6, 12, 8673, 12907089216, 1807),
    ("df", 172, 2523.237, 0.0016, 153, 3566, 13, 16, 18741, 46424886603, 3102),
    ("df", 124, 3111.274, 0.0005, 597, 8144, 12, 20, 23313, 227869561428, 2789),
    ("df", 198, 2484.87, 0.0016, 377, 5721, 9, 12, 19286, 47048505576, 2735),
    ("df", 174, 4150.409, 0.001, 222, 5894, 9, 12, 18078, 117858580944, 2423),
    ("df", 128, 2549.444, 0.0005, 161, 6053, 13, 20, 20924, 167586907060, 2870),
    ("df", 170, 458.387, 0.0005, 384, 3756, 6, 16, 18712, 26946514992, 3040),
    ("df", 174, 1806.959, 0.0005, 305, 7848, 10, 16, 23973, 136088248290, 3129),
    ("df", 94, 4893.761, 0.0016, 489, 7673, 9, 16, 16996, 81656245244, 3266),
    ("df", 136, 2013.089, 0.001, 264, 8725, 8, 12, 18250, 57709292250, 3558),
    ("df", 120, 658.947, 0.0016, 524, 17725, 6, 20, 29008, 18765855360, 5074),
    ("df", 92, 2848.902, 0.0016, 530, 1286, 13, 16, 9906, 27706121118, 1006),
    ("df", 236, 191.248, 0.001, 247, 9578, 7, 20, 35048, 10528839776, 5110),
    ("df", 136, 1611.494, 0.0016, 281, 5022, 12, 20, 20593, 32579794033, 3035),
    ("df", 102, 2141.673, 0.0016, 580, 1834, 6, 16, 11395, 23958933285, 1884),
    ("df", 106, 2951.865, 0.0016, 523, 5850, 11, 20, 18796, 54470563652, 2402),
    ("df", 206, 3826.472, 0.0016, 213, 6724, 13, 20, 29204, 109708651724, 4509),
    ("df", 178, 2095.099, 0.001, 486, 16474, 11, 20, 36448, 119949420352, 7477),
    ("df", 24, 993.407, 0.001, 435, 15834, 7, 16, 11693, 18246236613, 1707),
    ("df", 28, 4740.672, 0.0016, 108, 3744, 9, 16, 6858, 31918119552, 1077),
    ("df", 50, 2606.309, 0.0016, 588, 21143, 7, 20, 20353, 52077994514, 4209),
    ("df", 184, 2133.821, 0.0016, 445, 16835, 10, 20, 37375, 78295915750, 7717),
    ("df", 92, 344.508, 0.0005, 247, 2452, 11, 16, 11381, 12317701824, 1729),
    ("df", 42, 1255.745, 0.0005, 312, 9816, 10, 20, 13888, 54788715520, 1890),
    ("df", 164, 3148.481, 0.0005, 406, 14959, 8, 20, 33411, 330476386695, 6894),
    ("df", 74, 1015.356, 0.0016, 200, 1352, 10, 12, 7039, 7016644136, 1116),
    ("df", 114, 4201.004, 0.0005, 128, 3038, 8, 12, 11213, 147987424772, 1637),
    ("df", 180, 2973.83, 0.0016, 362, 6605, 13, 16, 23116, 67488340916, 3241),
    ("df", 92, 2329.734, 0.0005, 184, 1726, 7, 16, 10273, 75188867748, 1716),
    ("df", 100, 310.265, 0.001, 381, 10327, 6, 16, 19017, 9268201188, 3445),
    ];

    /// **A two-orbital molecule gets a cost rather than an exit.**
    ///
    /// The reference exits on every QROM with fewer entries than output bits,
    /// which is every small molecule. Both departures in the module docs
    /// exist for this case, so it is held to finish, to count more than the
    /// system register, and to scale as a cost should.
    #[test]
    fn a_small_molecule_is_costed() {
        let sf = SingleFactorization { rank: 3 }
            .cost(&inputs(4, 8.0))
            .expect("cost");
        assert!(sf.toffolis_per_step > 0);
        assert!(sf.logical_qubits > 4, "{}", sf.logical_qubits);
        assert_eq!(sf.toffolis, sf.toffolis_per_step * sf.steps);

        let df = DoubleFactorization {
            rank: 3,
            eigenvectors: 6,
            rotation_bits: DEFAULT_ROTATION_BITS,
        }
        .cost(&inputs(4, 6.0))
        .expect("cost");
        assert!(df.toffolis_per_step > 0);
        assert!(df.logical_qubits > 4);

        // Halving the precision doubles the steps and the total, and leaves
        // the step cost alone; the encoding does not know about ε.
        let tighter = SingleFactorization { rank: 3 }
            .cost(&Inputs {
                precision: 5e-4,
                ..inputs(4, 8.0)
            })
            .expect("cost");
        assert_eq!(tighter.toffolis_per_step, sf.toffolis_per_step);
        // Doubled up to the ceiling each count takes separately.
        assert!(tighter.steps.abs_diff(2 * sf.steps) <= 1);
    }

    /// The rotation-bit search picks what the reference picks where the
    /// reference is inside its domain, and never a negative cost.
    #[test]
    fn the_rotation_search_lands_where_the_reference_does() {
        // Reiher SF, first pass: the reference's `oh` minimum sits at seven
        // bits (probed directly from its arithmetic).
        assert_eq!(rotation_bits(201.0, 8.0, 20000.0), 7);
        // Li SF: L + 1 = 276 = 4 · 69, so the search sees 69 on nine bits.
        assert_eq!(rotation_bits(69.0, 9.0, 20000.0), 5);
        // A rank where the reference's continued expression goes negative
        // at one bit and picks it: here that entry is excluded and the
        // search lands on a real minimum.
        assert!(rotation_bits(1.0, 3.0, 20000.0) > 1);
    }

    /// The QROM costs at the reference's own examples, and past its exit.
    #[test]
    fn the_qrom_costs_match_the_reference_and_extend_below_it() {
        // QR(201, 20): k = 0.5·log2(10.05) ≈ 1.66 → k ∈ {1, 2}; value(1) =
        // 100.5 + 20 = 120.5, value(2) = 50.25 + 60 = 110.25 → k = 2, 111.
        assert_eq!(qrom(201.0, 20.0), (2.0, 111.0));
        // QI(201): k ≈ 3.8 → {3, 4}; value(3) = 25.125 + 8 = 33.1, value(4)
        // = 12.56 + 16 = 28.6 → k = 4, 29.
        assert_eq!(qrom_inverse(201.0), (4.0, 29.0));
        // Fewer entries than output bits: k = 0 and the cost is the entry count.
        assert_eq!(qrom(3.0, 20.0), (0.0, 3.0));
        // Two registers: exhaustive over 1..=16 each, strict comparison.
        let (p1, p2, cost) = qrom_two(201.0, 1485.0, 20.0);
        assert!(p1 >= 2.0 && p2 >= 2.0);
        let recomputed = (201.0 / p1).ceil() * (1485.0 / p2).ceil() + 20.0 * (p1 * p2 - 1.0);
        assert!((cost - recomputed).abs() < 1e-9, "{cost} vs {recomputed}");
    }

    /// `T′` carries both corrections with their signs.
    ///
    /// One orbital: `(11|11) = g`, so `T′ = h − ½g + g = h + ½g`. A sign slip
    /// on either term gives `h − ½g` or `h − 3g/2` instead.
    #[test]
    fn the_corrected_one_body_operator_has_both_terms() {
        let mut h = Matrix::zeros(1, 1);
        h.set(0, 0, -1.0);
        let corrected = corrected_one_body(&h, &[0.6]).expect("T'");
        assert!((corrected.get(0, 0) - (-1.0 + 0.3)).abs() < 1e-15);
    }

    /// `T′` from the vectors is `T′` from the array they reconstruct.
    #[test]
    fn the_corrected_operator_from_vectors_matches_the_array() {
        let n = 3;
        let mut h = Matrix::zeros(n, n);
        let mut w1 = Matrix::zeros(n, n);
        let mut w2 = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..n {
                h.set(p, q, 0.2 * p as f64 - 0.1 * q as f64);
                let v = 0.25 * (p as f64 + 1.0) * (q as f64 + 1.0);
                w1.set(p, q, v);
                let u = if p == q {
                    0.5
                } else {
                    0.1 * (p as f64 - q as f64)
                };
                w2.set(p, q, u);
                w2.set(q, p, u);
            }
        }
        let vectors = [w1, w2];
        let mut eri = vec![0.0; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        eri[((p * n + q) * n + r) * n + s] =
                            vectors.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
                    }
                }
            }
        }
        let from_array = corrected_one_body(&h, &eri).expect("array");
        let from_vectors = corrected_one_body_from_vectors(&h, &vectors).expect("vectors");
        for p in 0..n {
            for q in 0..n {
                assert!(
                    (from_array.get(p, q) - from_vectors.get(p, q)).abs() < 1e-13,
                    "({p},{q}): {} vs {}",
                    from_array.get(p, q),
                    from_vectors.get(p, q)
                );
            }
        }
    }

    /// The single-factorization one-norm by hand on one vector.
    #[test]
    fn lambda_single_by_hand() {
        let mut t = Matrix::zeros(2, 2);
        t.set(0, 0, 1.0);
        t.set(1, 1, -2.0);
        let mut w = Matrix::zeros(2, 2);
        w.set(0, 0, 0.5);
        w.set(0, 1, -0.5);
        w.set(1, 0, -0.5);
        w.set(1, 1, 0.5);
        let lambda = lambda_single(&t, &[w]).expect("lambda");
        assert!((lambda.one_body - 3.0).abs() < 1e-15);
        // Σ|W| = 2, squared 4, quartered 1.
        assert!((lambda.two_body - 1.0).abs() < 1e-15);
    }

    /// The second factorization keeps what Eq. (C41) keeps, and its one-norm
    /// is over what it kept.
    #[test]
    fn the_second_factorization_truncates_by_c41() {
        let ctx = Ctx::new();
        // Diagonal vectors, so the eigenvalues are the entries: one with
        // norm 3 and eigenvalues {2, 1}, one with norm 0.3 and {0.2, 0.1}.
        let mut big = Matrix::zeros(2, 2);
        big.set(0, 0, 2.0);
        big.set(1, 1, 1.0);
        let mut small = Matrix::zeros(2, 2);
        small.set(0, 0, 0.2);
        small.set(1, 1, 0.1);

        // Threshold 0.05: big keeps both (3·2, 3·1); small keeps 0.3·0.2 =
        // 0.06 and drops 0.3·0.1 = 0.03.
        let factors = double_factorize(&ctx, &[big.clone(), small.clone()], 0.05).expect("df");
        assert_eq!(factors.rank, 2);
        assert_eq!(factors.eigenvectors, 3);
        // Threshold 1.0: big keeps both, small keeps none, so L drops to 1.
        let coarse = double_factorize(&ctx, &[big, small], 1.0).expect("df");
        assert_eq!((coarse.rank, coarse.eigenvectors), (1, 2));

        let mut t = Matrix::zeros(2, 2);
        t.set(0, 0, 1.0);
        t.set(1, 1, -2.0);
        let lambda = lambda_double(&ctx, &t, &factors).expect("lambda");
        assert!((lambda.one_body - 3.0).abs() < 1e-12);
        // ¼(3² + 0.2²) = ¼(9 + 0.04) = 2.26.
        assert!(
            (lambda.two_body - 2.26).abs() < 1e-12,
            "{}",
            lambda.two_body
        );
    }

    #[test]
    fn inputs_outside_the_domain_are_refused() {
        let sf = SingleFactorization { rank: 3 };
        for bad in [
            Inputs {
                spin_orbitals: 3,
                ..inputs(4, 1.0)
            },
            inputs(4, 0.0),
            Inputs {
                precision: -1.0,
                ..inputs(4, 1.0)
            },
            Inputs {
                coefficient_bits: 0,
                ..inputs(4, 1.0)
            },
        ] {
            assert_eq!(sf.cost(&bad).expect_err("refused").code(), "INVALID_INPUT");
        }
        assert_eq!(
            SingleFactorization { rank: 0 }
                .cost(&inputs(4, 1.0))
                .expect_err("refused")
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            DoubleFactorization {
                rank: 2,
                eigenvectors: 0,
                rotation_bits: 16
            }
            .cost(&inputs(4, 1.0))
            .expect_err("refused")
            .code(),
            "INVALID_INPUT"
        );
    }
}
