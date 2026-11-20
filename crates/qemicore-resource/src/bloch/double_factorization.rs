//! The double-factorization Bloch-orbital block encoding: the Toffolis of one
//! walk step and the logical qubits.
//!
//! Each `Â_n(Q)` and `B̂_n(Q)` of the single factorization is diagonalised
//! momentum by momentum, `Σ_k U(Q,k) (Σ_p f_p n_{pkσ}) U(Q,k)†` (Eq. (45)),
//! and the circuit applies the basis change as Givens rotations on two
//! working registers of `N/2` qubits into which the orbitals at `k` and
//! `k⊖Q` are swapped. The rotation angles are the QROM's dominant output.
//!
//! # The source, and what was transcribed from where
//!
//! Rubin *et al.*, PRX Quantum 4, 040303 (2023), read as arXiv:2302.05531v1,
//! Appendix C 2. Eleven numbered costs, "Adding all these costs together gives
//! the total cost for block encoding the Hamiltonian":
//!
//! - Eq. (C21): the preparation over `ℓ`, with `L = 2N_k M` (the index runs
//!   over `Q`, `n` and the choice of `Â` or `B̂`) and `b_p1 = n_L + ℵ₁`.
//! - Eqs. (C22)–(C24): the QROM on `ℓ`, output
//!   `b_o = n_k + n_Ξ + n_{L,Ξ} + b_r + 1`, `n_{L,Ξ} = ⌈log(LΞ + N_k N/2)⌉`.
//! - Eq. (C25): the inner preparation, both uses.
//! - Eq. (C26): the rotation QROM of output `4Nℶ + n_k`, its erasure, the
//!   Givens rotations `16N(ℶ − 2)` and the spin swaps `2NN_k`.
//! - Eq. (C27): the inverse inner preparation. Eq. (C28): the inner
//!   reflection. Eqs. (C29)–(C30): the inverses of steps 1 and 2.
//!   Eq. (C31): the reflection of the walk. Step 10: two Toffolis.
//!   Eq. (C32): swaps into the working registers and the arithmetic for
//!   `k⊖Q`, `4NN_k + 12n_k`.
//! - Eqs. (50), (53): `λ_DF = Σ_{k,p} |λ_{k,p}| + ¼ Σ_{Q,n} [(Σ|f^A|)² +
//!   (Σ|f^B|)²]`. An input here.
//!
//! `LΞ = Σ_{Q,n,k} (Ξ_{Q,n,k,A} + Ξ_{Q,n,k,B})` (Eqs. (47), (C20)) is the
//! number of retained eigenvalues over everything; it is the integer the
//! formulas use, so it is the input, [`DoubleFactorization::eigenvectors`],
//! and the average `Ξ` is never formed.
//!
//! # Readings, all stated
//!
//! **`n_Ξ = ⌈log(N_k N/2)⌉`.** The source says only that "`n_Ξ` is the number
//! of bits needed for `Ξ_{K,p}` values of `p`". The inner register is "a
//! contiguous register for `K, p`" whose longest range is the one-body term's
//! `N_k N/2` ("replacing `N/2` with `NN_k/2` for the range of values for the
//! one-body term"), so that is the width taken, where Lee *et al.* have
//! `⌈log(N/2)⌉`.
//!
//! **`b_p2 = n_Ξ + ℵ₂ + 2`.** Eq. (C25) uses `b_p2` without defining it; this
//! is its definition in Lee *et al.* (2021), Appendix C, which the source says
//! it changes only as stated.
//!
//! **`η` is the power of two dividing `L + 1`,** the number of states of the
//! first register, as in Lee *et al.*; Eq. (C21) writes `η` without redefining
//! it. `n_L = ⌈log L⌉` is used as printed below Eq. (C21), although the
//! register holds `L + 1` values.
//!
//! **One `k` where the source writes one `k`.** Eqs. (C25)–(C27) cost two
//! QROMs — over `LΞ + NN_k/2` and over `LΞ` items — with a single `k_p2`,
//! `k_r`, `k′_r` and `k′_p2`. The minimum is taken over that common `k`.
//!
//! # Inconsistencies inside the source
//!
//! **The rotation QROM's output.** The text above the list says "the size of
//! the data output for the QROM for the Givens rotations is increased to
//! `2Nℶ`" and that it is "multiplied by a factor of 4" over Lee *et al.*'s
//! `Nℶ/2`; Eq. (C26) charges `(4Nℶ + n_k)(k_r − 1)` and its explanation says
//! "the term `4Nℶ(k_r − 1)` has been increased by a factor of 4". Eq. (C26) is
//! transcribed. It also charges that width once for two QROMs, where
//! Eq. (C25) writes `2b_p2(k_p2 − 1)` for its two; as printed.
//!
//! **The inner equal superposition is charged six times.** Eq. (C25) carries
//! `4(7n_Ξ + 2b_r − 6)` "including the second use", and Eq. (C27) a further
//! `2(7n_Ξ + 2b_r − 6)` for the inversion, "again including both uses"; Lee
//! *et al.*'s Eq. (C39) charges four in all. Both equations are summed as the
//! source says to.
//!
//! **The cutoff behind Table VI** is `1 × 10⁻³` in Section V D and
//! `1.0 × 10⁻⁴` in the table's caption.
//!
//! # Logical qubits: no expression is printed
//!
//! The source gives the qubit count only as "very similar to that for the
//! original double-factorized approach", with four differences in words.
//! [`Details::logical_qubits`] is Lee *et al.*'s Eq. (C40) — the expression
//! [`crate::encoding::DoubleFactorization`] already holds — with those four
//! applied: `NN_k` system qubits; `L`, `b_o` and `b_p2` as above; `N` more
//! qubits for the two working registers; the rotation QROM's output taken
//! from Eq. (C26), `k_r (4Nℶ + n_k)`, which also holds `k` (difference 1:
//! "because `K` is given in the QROM output in part 4 above, it does not need
//! to be added", and `Q` is in `b_o`). That is a reconstruction from a cited
//! formula and four cited sentences, not a transcription, and
//! [`TABLE_CHECK`] says so.
//!
//! # Nothing here is held to a table
//!
//! Tables III and VI print neither `M`, nor `Ξ`, nor `ℶ` for their
//! double-factorization rows, so no row can be recomputed. The tests hold the
//! step cost to a hand evaluation of Eqs. (C21)–(C32), and the scaling the
//! paper claims.

use qemicore_common::Result;

use super::{Cell, Qrom, SOURCE};
use crate::encoding::{BlockEncoding, Cost, Inputs};

/// Carried by every cost of this module.
pub const TABLE_CHECK: &str = "UNVERIFIED AGAINST TABLE: Rubin et al. Tables III and VI print neither the auxiliary rank M, nor the second-factorization rank Xi, nor beth for their DF rows, so no row can be recomputed; the logical qubits are Lee et al. (2021) Eq. (C40) with the four differences Appendix C 2 states in words, because the source prints no qubit expression";

/// Bits `ℶ` of each Givens-rotation angle. The source leaves `ℶ` a symbol;
/// this is the crate's existing default for the molecular circuit, Lee *et
/// al.*'s value for the Reiher Hamiltonian.
pub const DEFAULT_ANGLE_BITS: u32 = crate::encoding::DEFAULT_ROTATION_BITS;

/// The double-factorization symmetry-adapted block encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DoubleFactorization {
    /// The primitive cell and mesh.
    pub cell: Cell,
    /// `M`: auxiliary vectors retained for each momentum transfer `Q`, so
    /// that `L = 2N_k M`.
    pub auxiliary_rank: u64,
    /// `LΞ = Σ_{Q,n,k} (Ξ_{Q,n,k,A} + Ξ_{Q,n,k,B})`: eigenvalues retained by
    /// the second factorization, over everything.
    pub eigenvectors: u64,
    /// `ℶ`. See [`DEFAULT_ANGLE_BITS`].
    pub angle_bits: u32,
    /// `b_r`. See [`super::DEFAULT_ROTATION_BITS`].
    pub rotation_bits: u32,
}

/// Everything Appendix C 2 produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Details {
    /// `n_k`, the momentum-register width used.
    pub momentum_bits: u64,
    /// `L = 2N_k M`.
    pub first_rank: u64,
    /// `b_o`, Eq. (C23).
    pub offset_output_bits: u64,
    /// `4Nℶ + n_k`: the rotation QROM's output, Eq. (C26).
    pub rotation_output_bits: u64,
    /// The rotation QROM of Eq. (C26): `k_r` and the Toffolis of its two
    /// reads.
    pub rotation_qrom: Qrom,
    /// Toffolis of one step: the sum of Eqs. (C21)–(C32).
    pub toffolis_per_step: u64,
    /// Steps, Eq. (15).
    pub steps: u64,
    /// Logical qubits: Lee *et al.* Eq. (C40) with the four stated
    /// differences. See the module docs.
    pub logical_qubits: u64,
}

impl DoubleFactorization {
    /// Appendix C 2 for these inputs.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a cell outside the
    /// stated domain, an [`Inputs`] whose spin-orbital count is not `N N_k`,
    /// a one-norm or precision that is not positive and finite, widths
    /// outside their ranges (`ℶ ≥ 3`: the rotations cost `16N(ℶ − 2)`), or a
    /// zero rank; [`qemicore_common::QError::Numeric`] if a count leaves the
    /// range this build holds.
    #[expect(
        clippy::too_many_lines,
        reason = "one term per numbered cost of the appendix, in its order"
    )]
    pub fn details(&self, inputs: &Inputs) -> Result<Details> {
        let checked = super::check(&self.cell, inputs, self.rotation_bits)?;
        for (name, value) in [
            ("auxiliary_rank", self.auxiliary_rank),
            ("eigenvectors", self.eigenvectors),
        ] {
            if value == 0 {
                return Err(super::invalid(
                    name,
                    format!("a double factorization with {name} = 0 encodes nothing"),
                ));
            }
        }
        if !(3..=crate::encoding::MAX_PRECISION_BITS).contains(&self.angle_bits) {
            return Err(super::invalid(
                "angle_bits",
                format!(
                    "{} bits per rotation angle; the Givens rotations cost 16N(beth - 2), so \
                     beth is 3..={}",
                    self.angle_bits,
                    crate::encoding::MAX_PRECISION_BITS
                ),
            ));
        }
        let s = |x: u64| i128::from(x);
        let cost = |toffolis: u128, what: &str| super::signed(toffolis, what);
        let cell_n = self.cell.spin_orbitals;
        let system = i128::from(self.cell.system_qubits());
        let n_k = self.cell.momentum_bits()?;
        let (aleph_1, aleph_2) = (checked.coefficient_bits, checked.coefficient_bits);
        let b_r = checked.rotation_bits;
        let beth = u64::from(self.angle_bits);
        // L = 2N_k M, "computed from the number of values of Q and n".
        let rank = super::items(
            2 * u128::from(self.cell.k_points()) * u128::from(self.auxiliary_rank),
            "L = 2 N_k M",
        )?;
        let first = rank + 1;
        // LΞ items for the two-body part, and N_k N/2 more with the one-body
        // term.
        let two_body = super::items(u128::from(self.eigenvectors), "L Xi")?;
        let with_one_body = two_body + u128::from(self.cell.system_qubits() / 2);
        let n_l = super::ceil_log2(rank);
        let eta = super::power_of_two_factor(first);
        // The contiguous (k, p) register; see the module docs.
        let n_xi = super::ceil_log2(u128::from(self.cell.system_qubits() / 2));
        // Eq. (C24).
        let n_l_xi = super::ceil_log2(with_one_body);
        let b_p1 = n_l + aleph_1;
        // Eq. (C23): b_o = n_k + n_Ξ + n_{L,Ξ} + b_r + 1.
        let b_o = n_k + n_xi + n_l_xi + b_r + 1;
        let b_p2 = n_xi + aleph_2 + 2;
        let rotation_output = 4 * cell_n * beth + n_k;
        let both = [with_one_body, two_body];

        // Step 1, Eq. (C21): (3n_L − 3η + 2b_r − 9) + ⌈(L+1)/k⌉ +
        // b_p1(k − 1) + ℵ₁ + n_L.
        let superposition = 3 * s(n_l) - 3 * s(eta) + 2 * s(b_r) - 9;
        let step_1 = superposition
            + cost(super::qrom(&[first], b_p1, 1).toffolis, "Eq. (C21)")?
            + s(aleph_1)
            + s(n_l);
        // Step 2, Eq. (C22): ⌈(L+1)/k_o⌉ + b_o(k_o − 1).
        let step_2 = cost(super::qrom(&[first], b_o, 1).toffolis, "Eq. (C22)")?;
        // Step 3, Eq. (C25), parts (a)–(d).
        let inner_superposition = 7 * s(n_xi) + 2 * s(b_r) - 6;
        let step_3 = 4 * inner_superposition
            + 4 * (s(n_l_xi) - 1)
            + cost(super::qrom(&both, b_p2, 2).toffolis, "Eq. (C25)")?
            + 4 * (s(aleph_2) + s(n_xi));
        // Step 4, Eq. (C26): the rotation QROM and its erasure, steps 4(a)
        // and 4(h), the Givens rotations and the spin swaps.
        let rotation_qrom = super::qrom(&both, rotation_output, 1);
        let step_4 = cost(rotation_qrom.toffolis, "Eq. (C26)")?
            + cost(super::qrom_erasure(&both, 2).toffolis, "Eq. (C26)")?
            + 4 * (s(n_l_xi) - 1)
            + 16 * s(cell_n) * (s(beth) - 2)
            + 2 * system
            + 2;
        // Step 5, Eq. (C27).
        let step_5 = 2 * inner_superposition
            + 2 * (s(n_l_xi) - 1)
            + cost(super::qrom_erasure(&both, 2).toffolis, "Eq. (C27)")?
            + 2 * (s(aleph_2) + s(n_xi));
        // Step 6, Eq. (C28).
        let step_6 = s(n_xi) + s(aleph_2) + 2;
        // Step 7 is "already accounted for above".
        // Step 8, Eqs. (C29)–(C30).
        let step_8 = superposition
            + cost(super::qrom_erasure(&[first], 1).toffolis, "Eq. (C29)")?
            + s(aleph_1)
            + s(n_l)
            + cost(super::qrom_erasure(&[first], 1).toffolis, "Eq. (C30)")?;
        // Step 9, Eq. (C31).
        let step_9 = s(n_l) + s(n_xi) + s(aleph_1) + s(aleph_2) + 1;
        // Step 10.
        let step_10 = 2;
        // Step 11, Eq. (C32).
        let step_11 = 4 * system + 12 * s(n_k);
        let step = step_1
            + step_2
            + step_3
            + step_4
            + step_5
            + step_6
            + step_8
            + step_9
            + step_10
            + step_11;

        // Lee et al. Eq. (C40), with the four differences of Appendix C 2.
        let qubits = (2 * s(super::ceil_log2(u128::from(checked.steps) + 1)) - 1)
            // The system, N N_k (difference 3).
            + system
            // The ℓ register, its rotated qubit and its success flag.
            + (s(n_l) + 2)
            // The first preparation: alt, keep, the superposition, one flag.
            + (s(n_l) + 2 * s(aleph_1) + 1)
            // The QROM on ℓ, which now also outputs Q (difference 1).
            + s(b_o)
            // The inner register, its rotated qubit and its success flag.
            + (s(n_xi) + 2)
            // The inner preparation's output, and its superposition and flag.
            + s(b_p2)
            + (s(aleph_2) + 1)
            // The rotation QROM, which also outputs k (differences 1 and 4).
            + s(rotation_qrom.split) * s(rotation_output)
            // The phase-gradient state, and two control qubits.
            + s(beth)
            + 2
            // The two working registers of N/2 qubits (difference 2).
            + s(cell_n);
        Ok(Details {
            momentum_bits: n_k,
            first_rank: super::count(i128::try_from(rank).map_err(|_| super::overflow("L"))?, "L")?,
            offset_output_bits: b_o,
            rotation_output_bits: rotation_output,
            rotation_qrom,
            toffolis_per_step: super::count(step, "the sum of Eqs. (C21)-(C32)")?,
            steps: checked.steps,
            logical_qubits: super::count(qubits, "the qubit count")?,
        })
    }
}

impl BlockEncoding for DoubleFactorization {
    fn name(&self) -> &'static str {
        "bloch-double-factorization"
    }

    /// `inputs.coefficient_bits` is used for both `ℵ₁` and `ℵ₂`.
    fn cost(&self, inputs: &Inputs) -> Result<Cost> {
        let d = self.details(inputs)?;
        let toffolis = d
            .toffolis_per_step
            .checked_mul(d.steps)
            .ok_or_else(|| super::overflow("the Toffoli count"))?;
        Ok(Cost {
            encoding: self.name(),
            toffolis_per_step: d.toffolis_per_step,
            steps: d.steps,
            toffolis,
            logical_qubits: d.logical_qubits,
            rotation_bits: self.rotation_bits,
            model: format!(
                "double-factorization Bloch-orbital qubitization after {SOURCE}, Appendix C 2: \
                 N = {n} spin orbitals per cell on a {mesh:?} mesh (N_k = {nk}), M = {m} \
                 auxiliary vectors per momentum transfer so L = 2 N_k M = {l}, L Xi = {xi} \
                 retained eigenvalues, n_k = {n_k} momentum bits ({register}), aleph_1 = \
                 aleph_2 = {aleph}, beth = {beth}, b_r = {b_r}. One step = {step} Toffolis, the \
                 sum of Eqs. (C21)-(C32) as the appendix directs, with n_Xi = \
                 ceil(log(N_k N/2)), b_p2 = n_Xi + aleph_2 + 2 (Lee et al. 2021) and eta the \
                 power of two dividing L + 1; the rotation QROM outputs 4 N beth + n_k = {out} \
                 bits (Eq. (C26); the text above it says 2 N beth) at k_r = {k_r}. steps = \
                 ceil(pi lambda/(2 eps)) = {steps} with lambda = {lambda:.6} and eps = {eps} \
                 (Eq. (15)); lambda and eps must both be for the whole cell or both per cell. \
                 Logical qubits exclude magic-state factories and routing. {TABLE_CHECK}.",
                n = self.cell.spin_orbitals,
                mesh = self.cell.mesh,
                nk = self.cell.k_points(),
                m = self.auxiliary_rank,
                l = d.first_rank,
                xi = self.eigenvectors,
                n_k = d.momentum_bits,
                register = if self.cell.momentum_register.is_some() {
                    "declared by the caller"
                } else {
                    "Eq. (A12)"
                },
                aleph = inputs.coefficient_bits,
                beth = self.angle_bits,
                b_r = self.rotation_bits,
                step = d.toffolis_per_step,
                out = d.rotation_output_bits,
                k_r = d.rotation_qrom.split,
                steps = d.steps,
                lambda = inputs.lambda,
                eps = inputs.precision,
            ),
        })
    }
}
