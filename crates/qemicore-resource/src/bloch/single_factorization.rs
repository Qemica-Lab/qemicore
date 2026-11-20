//! The single-factorization Bloch-orbital block encoding: the Toffolis of one
//! walk step and the logical qubits.
//!
//! The two-body operator is `½ Σ_{Q,n} (Â_n(Q)² + B̂_n(Q)²)` over `N_k` momentum
//! transfers and `M` auxiliary (Cholesky or density-fitting) vectors per
//! transfer (Eq. (34)); the circuit prepares `(Q, n)`, block-encodes `Â` or
//! `B̂` twice around a reflection, and so outputs `O(N_k² N³)` numbers by QROM
//! where the supercell circuit outputs `O(N_k³ N³)`.
//!
//! # The source, and what was transcribed from where
//!
//! Rubin *et al.*, PRX Quantum 4, 040303 (2023), read as arXiv:2302.05531v1,
//! Appendix B 2. The appendix prints no total; it lists ten steps "with the
//! same numbering as in" Lee *et al.* (2021) with the cost of each, and the
//! step cost here is their sum, each term commented with its step:
//!
//! - Eqs. (B7)–(B9): the outer preparation over `ℓ = (Q, n)`,
//!   `n_MN = ⌈log(MN_k + 1)⌉`, output `b_MN = ℵ₁ + n_MN + 2n_k + 2`.
//! - Eqs. (B11)–(B12): the inner preparation over `P = N_k N²/2` values of
//!   `(k, p, q)` and the real/imaginary flag, output
//!   `b_p = 2n_k + 4n_N + ℵ₂ + 3`, on two registers.
//! - Eq. (B13): its erasure. Eq. (B14): the erasure of the outer QROM.
//! - Eq. (B15): the logical qubits.
//! - Eq. (39): `λ_V = ½ Σ_{Q,n} (Σ_{k,pq} |Re L| + |Im L|)²`, with `λ_H̃₁` of
//!   Eq. (26) for the one-body part. Both are inputs here.
//!
//! One `ℵ` is used for both `ℵ₁` and `ℵ₂`: [`Inputs::coefficient_bits`].
//!
//! # Readings, all stated
//!
//! **Inverse steps cost what the forward steps cost, QROM apart.** Step 5 says
//! so in words ("the complexities are the same except the QROM complexity");
//! step 8 says only that "the complexity of the QROM is reduced", and is read
//! the same way.
//!
//! **`b_p` is Eq. (B11), `2n_k + 4n_N + ℵ₂ + 3`.** The sentence under Eq. (B15)
//! repeats it as `2n_k + 2n_N + ℵ₂ + 3`. Table VI settles it: with `4n_N` the
//! `R3̄m` `[2,2,2]` row is 89,162 qubits, the printed figure; with `2n_N` it is
//! 64,586.
//!
//! **Eq. (B15) is used as printed, `L` included.** Its last term is
//! `⌈log(L/k_p2)⌉` with `L = N_k N(N + 2)/4` given below it — the item count
//! of a circuit that prepares only `p ≤ q` — where the QROM it addresses
//! holds `P = N_k N²/2` items (Eq. (B12)). The main text (Section III B) says
//! the preparation is over `p ≤ q`; the appendix says "we no longer take
//! advantage of `p, q` symmetry". The Toffoli cost follows the appendix; the
//! qubit expression is the printed one, which differs from `⌈log(P/k_p2)⌉` by
//! at most one qubit.
//!
//! # Table VI: what reproduces
//!
//! The eight single-factorization rows of Table VI print `λ`, `N`, the mesh,
//! the Toffoli count to three figures and the logical qubits. The text gives
//! the auxiliary rank ("eight times the number of molecular orbitals",
//! `M = 4N`). `ℵ`, `b_r` and `ε` are not printed; with `ℵ = 10`, `b_r = 7` and
//! `ε = 1.6 mHa`:
//!
//! - the four rows with `N_x = N_y = N_z` reproduce the Toffoli count to its
//!   three printed figures and the qubits to 0, 2, 6 and 7 of up to 839,487;
//! - the four rows with an unequal mesh do not: Eq. (A12) gives Toffolis 2–5%
//!   and qubits 4–8% below the table. With a momentum register of
//!   `3 max_i ⌈log N_i⌉` bits declared instead they reproduce as well as the
//!   others (see [`super`]).
//!
//! [`TABLE_CHECK`] carries that in every cost.

use qemicore_common::Result;

use super::{Cell, QromTwo, SOURCE};
use crate::encoding::{BlockEncoding, Cost, Inputs};

/// Carried by every cost of this module.
pub const TABLE_CHECK: &str = "Rubin et al. Table VI, eight SF rows, from its printed lambda, N and mesh with M = 4N, aleph = 10, b_r = 7, eps = 1.6 mHa (the last three not printed): the four rows with N_x = N_y = N_z reproduce the Toffoli count to its three printed figures and the logical qubits within 7; UNVERIFIED AGAINST TABLE on the four rows with an unequal mesh, where Eq. (A12) gives Toffolis 2-5% and qubits 4-8% below the table and a declared momentum register of 3 max ceil(log N_i) bits reproduces them";

/// The single-factorization symmetry-adapted block encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleFactorization {
    /// The primitive cell and mesh.
    pub cell: Cell,
    /// `M`: auxiliary vectors retained for each momentum transfer `Q`.
    pub auxiliary_rank: u64,
    /// `b_r`. See [`super::DEFAULT_ROTATION_BITS`].
    pub rotation_bits: u32,
}

/// Everything Appendix B 2 produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Details {
    /// `n_k`, the momentum-register width used.
    pub momentum_bits: u64,
    /// `P = N_k N²/2`: items of the inner preparation for one `ℓ`.
    pub inner_items: u64,
    /// `b_p`, Eq. (B11).
    pub inner_output_bits: u64,
    /// The inner QROM of the first block encoding, Eq. (B12) over
    /// `(MN_k + 1) × P` items; its splits are the ones Eq. (B15) holds.
    pub inner_qrom: QromTwo,
    /// Toffolis of one step: the sum of steps 1–10.
    pub toffolis_per_step: u64,
    /// Steps, Eq. (15).
    pub steps: u64,
    /// Logical qubits, Eq. (B15).
    pub logical_qubits: u64,
}

impl SingleFactorization {
    /// Appendix B 2, steps 1–10 and Eq. (B15), for these inputs.
    ///
    /// # Errors
    /// [`qemicore_common::QError::InvalidInput`] for a cell outside the
    /// stated domain, an [`Inputs`] whose spin-orbital count is not `N N_k`,
    /// a one-norm or precision that is not positive and finite, widths
    /// outside `1..=`[`crate::encoding::MAX_PRECISION_BITS`], or `M = 0`;
    /// [`qemicore_common::QError::Numeric`] if a count leaves the range this
    /// build holds.
    pub fn details(&self, inputs: &Inputs) -> Result<Details> {
        let checked = super::check(&self.cell, inputs, self.rotation_bits)?;
        if self.auxiliary_rank == 0 {
            return Err(super::invalid(
                "auxiliary_rank",
                "a single factorization with no auxiliary vector encodes nothing".into(),
            ));
        }
        let s = |x: u64| i128::from(x);
        let (cell_n, n_points) = (
            u128::from(self.cell.spin_orbitals),
            u128::from(self.cell.k_points()),
        );
        let system = i128::from(self.cell.system_qubits());
        let n_k = self.cell.momentum_bits()?;
        let n_n = self.cell.band_bits();
        let (aleph_1, aleph_2) = (checked.coefficient_bits, checked.coefficient_bits);
        let b_r = checked.rotation_bits;
        let m = u128::from(self.auxiliary_rank);
        // The ℓ register: MN_k values of (Q, n) and one for the one-body term.
        let outer = super::items(m * n_points + 1, "M N_k + 1")?;
        let outer_two_body = outer - 1;
        // P = N_k N²/2: a factor 2 for real and imaginary parts, N_k for k,
        // N²/4 for p, q (step 2(a)).
        let inner = super::items(n_points * cell_n * cell_n / 2, "N_k N^2/2")?;
        super::items(outer.saturating_mul(inner), "(M N_k + 1) N_k N^2/2")?;
        let log_m = super::ceil_log2(m);
        // Eq. (B7).
        let n_mn = super::ceil_log2(outer);
        let n_p = super::ceil_log2(inner);
        // "η being the largest number such that 2^η is a factor of P".
        let eta = super::power_of_two_factor(inner);
        // Eq. (B8): b_MN = ℵ₁ + n_MN + 2n_k + 2.
        let b_mn = aleph_1 + n_mn + 2 * n_k + 2;
        // Eq. (B11): b_p = 2n_k + 4n_N + ℵ₂ + 3.
        let b_p = 2 * n_k + 4 * n_n + aleph_2 + 3;

        let cost = |toffolis: u128, what: &str| super::signed(toffolis, what);
        // Step 1, without its QROM: (a) 3n_MN + 2b_r − 9, (c) the inequality
        // test ℵ₁, (d) the controlled swap n_k + ⌈log M⌉ + 1.
        let outer_fixed = (3 * s(n_mn) + 2 * s(b_r) - 9) + s(aleph_1) + (s(n_k) + s(log_m) + 1);
        // Step 1(b), Eq. (B9): ⌈(MN_k + 1)/k⌉ + b_MN(k − 1).
        let step_1 = outer_fixed + cost(super::qrom(&[outer], b_mn, 1).toffolis, "Eq. (B9)")?;
        // Step 2, without its QROM: (a) 3n_P − 3η + 2b_r − 9, (c) ℵ₂, (d) the
        // controlled swap n_k + 2n_N + 1.
        let inner_fixed =
            (3 * s(n_p) - 3 * s(eta) + 2 * s(b_r) - 9) + s(aleph_2) + (s(n_k) + 2 * s(n_n) + 1);
        // Step 3: computing k⊖Q and k′⊖Q, 4n_k.
        let arithmetic = 4 * s(n_k);
        // Step 4: four controlled Pauli strings at NN_k/2 − 1, one Toffoli
        // for their control qubits, and the spin-controlled swaps NN_k.
        let select = 4 * (system / 2 - 1) + 1 + system;
        // Steps 2–5 for a first register of `rows` values: prepare by
        // Eq. (B12), select, and reverse by Eq. (B13).
        let block = |rows: u128| -> Result<(i128, QromTwo)> {
            let forward = super::qrom_two(rows, inner, b_p);
            let reverse = super::qrom_two_erasure(rows, inner);
            Ok((
                (inner_fixed + cost(forward.toffolis, "Eq. (B12)")? + arithmetic)
                    + select
                    + (inner_fixed + cost(reverse.toffolis, "Eq. (B13)")? + arithmetic),
                forward,
            ))
        };
        let (first, inner_qrom) = block(outer)?;
        // Step 6: the reflection between the two block encodings.
        let step_6 = s(n_p) + s(aleph_2) + 5;
        // Step 7: steps 2–5 again with MN_k for MN_k + 1, and four Toffolis
        // to control SELECT on ℓ ≠ 0.
        let step_7 = block(outer_two_body)?.0 + 4;
        // Step 8: step 1 inverted, its QROM by Eq. (B14).
        let step_8 = outer_fixed + cost(super::qrom_erasure(&[outer], 1).toffolis, "Eq. (B14)")?;
        // Step 9: the reflection of the walk.
        let step_9 = s(n_mn) + s(n_p) + s(aleph_1) + s(aleph_2) + 4;
        // Step 10: unary iteration on the phase-estimation control and the
        // controlled reflection.
        let step_10 = 2;
        let step = step_1 + first + step_6 + step_7 + step_8 + step_9 + step_10;

        // Eq. (B15), with the L = N_k N(N + 2)/4 printed below it.
        let printed_l = n_points * cell_n * (cell_n + 2) / 4;
        let qubits = 2 * s(super::ceil_log2(u128::from(checked.steps)))
            + system
            + s(n_mn)
            + s(n_p)
            + 2 * s(n_k)
            + 2 * s(log_m)
            + 2 * s(aleph_1)
            + s(aleph_2)
            + s(b_r)
            + 9
            + s(b_p) * s(inner_qrom.first) * s(inner_qrom.second)
            + s(super::address_bits(outer, inner_qrom.first))
            + s(super::address_bits(printed_l, inner_qrom.second));
        Ok(Details {
            momentum_bits: n_k,
            inner_items: super::count(
                i128::try_from(inner).map_err(|_| super::overflow("N_k N^2/2"))?,
                "N_k N^2/2",
            )?,
            inner_output_bits: b_p,
            inner_qrom,
            toffolis_per_step: super::count(step, "the sum of steps 1-10")?,
            steps: checked.steps,
            logical_qubits: super::count(qubits, "Eq. (B15)")?,
        })
    }
}

impl BlockEncoding for SingleFactorization {
    fn name(&self) -> &'static str {
        "bloch-single-factorization"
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
                "single-factorization Bloch-orbital qubitization after {SOURCE}, Appendix B 2: \
                 N = {n} spin orbitals per cell on a {mesh:?} mesh (N_k = {nk}), M = {m} \
                 auxiliary vectors per momentum transfer, n_k = {n_k} momentum bits ({register}), \
                 aleph_1 = aleph_2 = {aleph}, b_r = {b_r}. One step = {step} Toffolis, the sum of \
                 the appendix's steps 1-10 (it prints no total): outer preparation over \
                 M N_k + 1 values (Eqs. (B7)-(B9)) and its inverse (Eq. (B14)); two block \
                 encodings of A/B, each an inner preparation over P = N_k N^2/2 = {p} items of \
                 b_p = 2 n_k + 4 n_N + aleph_2 + 3 = {b_p} bits (Eqs. (B11)-(B12), k_p1 = {k1}, \
                 k_p2 = {k2} for the first), SELECT and the inverse (Eq. (B13)), inverse steps \
                 costed as the forward ones apart from the QROM; the reflections of steps 6 and \
                 9. steps = ceil(pi lambda/(2 eps)) = {steps} with lambda = {lambda:.6} and \
                 eps = {eps} (Eq. (15)); lambda and eps must both be for the whole cell or both \
                 per cell. Logical qubits by Eq. (B15) as printed, with b_p of Eq. (B11), \
                 excluding magic-state factories and routing. {TABLE_CHECK}.",
                n = self.cell.spin_orbitals,
                mesh = self.cell.mesh,
                nk = self.cell.k_points(),
                m = self.auxiliary_rank,
                n_k = d.momentum_bits,
                register = if self.cell.momentum_register.is_some() {
                    "declared by the caller"
                } else {
                    "Eq. (A12)"
                },
                aleph = inputs.coefficient_bits,
                b_r = self.rotation_bits,
                step = d.toffolis_per_step,
                p = d.inner_items,
                b_p = d.inner_output_bits,
                k1 = d.inner_qrom.first,
                k2 = d.inner_qrom.second,
                steps = d.steps,
                lambda = inputs.lambda,
                eps = inputs.precision,
            ),
        })
    }
}
