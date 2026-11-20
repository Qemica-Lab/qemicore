//! Matrix-product-state simulation: the basic tensor-network backend.
//!
//! The state of `n` qubits is held as a chain of `n` three-index tensors with
//! open boundaries, `ψ(s₀ … s_{n−1}) = A₀[s₀] · A₁[s₁] ⋯ A_{n−1}[s_{n−1}]`.
//! The size of the matrices — the *bond dimension* — is what the entanglement
//! across each cut demands, so a weakly entangled state on hundreds of qubits
//! costs a few kilobytes, and a state that needs more than the cap allows is
//! *truncated*, with the loss reported.
//!
//! # Truncation is never silent
//!
//! A two-qubit gate is applied by contracting the two site tensors, applying
//! the gate, and splitting the block again by a singular value decomposition
//! (one-sided Jacobi, in `svd.rs`, which keeps the small singular values to
//! relative accuracy). The chain is kept in mixed canonical form with its
//! orthogonality centre on the block, so the singular values are the Schmidt
//! coefficients of the whole state across that bond and discarding some of
//! them is an orthogonal projection of the state vector: discarding the set
//! `D` moves the vector by exactly `√w`, `w = Σ_{j∈D} σ_j²`.
//!
//! Three rules discard, in this order: a singular value at or below
//! [`RANK_TOLERANCE`] times the largest is dropped (it is rounding residue,
//! and its left vector is not defined); then the smallest are dropped while
//! their summed squares stay at or below `cutoff` times the block's squared
//! norm; then the list is cut to `max_bond`. Every `w`, from every rule, is
//! added to [`Truncation::discarded_weight`], and every `√w` to
//! [`Truncation::error_norm_bound`].
//!
//! The state is **not renormalised** after a truncation. Its squared norm
//! falls by `w`, [`Mps::norm_squared`] says by how much, and expectation
//! values are the bilinear form of the stored tensors.
//!
//! # What the report bounds
//!
//! For a circuit of unitary gates, write `φ` for the stored vector and `ψ` for
//! the exact one. Each truncation is a projection that moves the vector by
//! `√w_k`, and everything applied afterwards — a unitary or another
//! projection — is a contraction, so by the triangle inequality
//! `‖ψ − φ‖ ≤ Σ_k √w_k`, the reported `error_norm_bound`. The component of
//! `φ` orthogonal to `ψ` is no longer than that, which gives
//! `1 − |⟨ψ|φ⟩|²/⟨φ|φ⟩ ≤ (Σ_k √w_k)² / ⟨φ|φ⟩`
//! ([`Truncation::infidelity_bound`]). After a single truncation the loss is
//! exactly `w`. A mid-circuit measurement rescales the surviving branch and is
//! not a contraction: for a circuit that measures, the discarded weight is
//! still reported but this module claims no fidelity bound from it.
//!
//! # Conventions
//!
//! Site `j` is qubit `j`, bit `j` of a basis-state index, least significant
//! first. A gate on two qubits that are not neighbours is applied by swapping
//! one of them along the chain, applying the gate and swapping back; every
//! swap is a two-site update like any other and may truncate. `Ccz` is applied
//! as five two-qubit gates (Barenco et al.'s construction with `V = S`) and
//! `Ccx` as `H · Ccz · H`, both exact. Measurement follows the draw discipline
//! of [`crate::rng`], so on one seed an untruncated run reads the same
//! outcomes as the statevector backend. The circuit's global phase is applied.
//!
//! # Limits
//!
//! [`MAX_QUBITS`] sites and a bond dimension of at most [`MAX_BOND`]. The
//! workspace of every two-site update is reserved against the context's
//! memory budget, and the size the whole chain would have after the update is
//! admitted against it before the new tensors are installed. The
//! decomposition is a dense Jacobi SVD, cubic in the bond dimension with a
//! large constant: this is a correct basic backend, not a fast one.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate, Instruction};
use qemicore_tensor::workspace::Reservation;

use crate::rng::SplitMix64;
use crate::svd::svd;

/// Largest chain: the largest register a circuit may declare.
pub const MAX_QUBITS: usize = 4096;

/// Largest bond dimension `Options::max_bond` may ask for.
pub const MAX_BOND: usize = 1024;

/// Bond dimension cap when the caller does not choose one.
pub const DEFAULT_MAX_BOND: usize = 64;

/// A singular value at or below this fraction of the largest is rounding
/// residue and is dropped; its squared weight is still reported.
pub const RANK_TOLERANCE: f64 = 1e-14;

/// Chains of at most this many qubits can be expanded to all amplitudes.
pub const DENSE_MAX_QUBITS: usize = crate::statevector::MAX_QUBITS;

/// How a run is seeded and truncated.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Seed of the measurement stream; `None` takes `Ctx::seed`.
    pub seed: Option<u64>,
    /// Largest bond dimension kept, `1..=MAX_BOND`.
    pub max_bond: usize,
    /// Fraction of a block's squared norm that one truncation may discard on
    /// top of the rank rule, in `[0, 1)`. Zero discards nothing by this rule.
    pub cutoff: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            seed: None,
            max_bond: DEFAULT_MAX_BOND,
            cutoff: 0.0,
        }
    }
}

/// What truncation has cost so far.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Truncation {
    /// `Σ_k w_k`: the summed squares of every singular value discarded.
    pub discarded_weight: f64,
    /// `Σ_k √w_k`: for a unitary circuit, an upper bound on the distance
    /// between the stored vector and the exact one.
    pub error_norm_bound: f64,
    /// Number of decompositions that discarded a singular value above the
    /// rank tolerance — that is, that lost something other than rounding.
    pub truncations: usize,
    /// Largest bond dimension the chain has held.
    pub largest_bond: usize,
}

impl Truncation {
    /// `(Σ_k √w_k)² / ⟨φ|φ⟩`, capped at one: for a unitary circuit, an upper
    /// bound on the infidelity between the normalised stored state and the
    /// exact one. `norm_squared` is [`Mps::norm_squared`] of the stored state.
    #[must_use]
    pub fn infidelity_bound(&self, norm_squared: f64) -> f64 {
        if norm_squared > 0.0 {
            (self.error_norm_bound * self.error_norm_bound / norm_squared).min(1.0)
        } else {
            1.0
        }
    }
}

/// What a run returns.
#[derive(Debug, Clone)]
pub struct Output {
    /// The final state, global phase applied, not renormalised.
    pub state: Mps,
    /// The classical register; a bit never written reads `false`.
    pub clbits: Vec<bool>,
    /// Number of `Measure` instructions executed.
    pub measurements: usize,
    /// Number of `Reset` instructions executed.
    pub resets: usize,
    /// What truncation cost; the same record [`Mps::truncation`] returns.
    pub truncation: Truncation,
}

/// One site tensor `A[l, s, r]`, stored at `(l·2 + s)·right + r`.
#[derive(Debug, Clone)]
struct Site {
    left: usize,
    right: usize,
    data: Vec<Complex>,
}

/// A matrix-product state with open boundaries.
#[derive(Debug, Clone)]
pub struct Mps {
    sites: Vec<Site>,
    /// Sites left of this one are left-canonical and sites right of it
    /// right-canonical.
    center: usize,
    max_bond: usize,
    cutoff: f64,
    truncation: Truncation,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "qemicore_sim::mps".into(),
        message: message.into(),
    }
}

/// `a · b` for row-major `rows × inner` and `inner × cols` matrices.
fn matmul(a: &[Complex], b: &[Complex], rows: usize, inner: usize, cols: usize) -> Vec<Complex> {
    let mut out = vec![Complex::ZERO; rows * cols];
    for (a_row, out_row) in a.chunks(inner.max(1)).zip(out.chunks_mut(cols.max(1))) {
        for (x, b_row) in a_row.iter().zip(b.chunks(cols.max(1))) {
            for (o, y) in out_row.iter_mut().zip(b_row) {
                *o += *x * *y;
            }
        }
    }
    out
}

fn pauli_matrix(pauli: Pauli) -> [Complex; 4] {
    let (o, l, i) = (Complex::ZERO, Complex::ONE, Complex::I);
    match pauli {
        Pauli::I => [l, o, o, l],
        Pauli::X => [o, l, l, o],
        Pauli::Y => [o, -i, i, o],
        Pauli::Z => [l, o, o, -l],
    }
}

/// The 4×4 matrix of a two-qubit gate over the local index
/// `first·2 + second` of its operands, row-major; `None` for other gates.
fn two_qubit_matrix(gate: Gate) -> Option<[Complex; 16]> {
    let mut m = [Complex::ZERO; 16];
    let mut set = |row: usize, col: usize, value: Complex| m[row * 4 + col] = value;
    match gate {
        Gate::Cx => {
            set(0, 0, Complex::ONE);
            set(1, 1, Complex::ONE);
            set(3, 2, Complex::ONE);
            set(2, 3, Complex::ONE);
        }
        Gate::Cy => {
            set(0, 0, Complex::ONE);
            set(1, 1, Complex::ONE);
            set(3, 2, Complex::I);
            set(2, 3, -Complex::I);
        }
        Gate::Cz => {
            set(0, 0, Complex::ONE);
            set(1, 1, Complex::ONE);
            set(2, 2, Complex::ONE);
            set(3, 3, -Complex::ONE);
        }
        Gate::Swap => {
            set(0, 0, Complex::ONE);
            set(2, 1, Complex::ONE);
            set(1, 2, Complex::ONE);
            set(3, 3, Complex::ONE);
        }
        _ => return None,
    }
    Some(m)
}

/// `diag(1, 1, 1, phase)`: a controlled phase.
fn controlled_phase(phase: Complex) -> [Complex; 16] {
    let mut m = [Complex::ZERO; 16];
    m[0] = Complex::ONE;
    m[5] = Complex::ONE;
    m[10] = Complex::ONE;
    m[15] = phase;
    m
}

/// The same gate with its two operands exchanged.
fn exchange_operands(m: &[Complex; 16]) -> [Complex; 16] {
    let flip = |i: usize| ((i & 1) << 1) | (i >> 1);
    let mut out = [Complex::ZERO; 16];
    for row in 0..4 {
        for col in 0..4 {
            out[flip(row) * 4 + flip(col)] = m[row * 4 + col];
        }
    }
    out
}

impl Mps {
    /// `|0…0⟩` on `qubits` sites, every bond of dimension one.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_QUBITS`] sites or [`MAX_BOND`];
    /// [`QError::InvalidInput`] for an empty chain, a zero bond cap or a
    /// cutoff outside `[0, 1)`.
    pub fn zero(qubits: usize, options: &Options) -> Result<Self> {
        if qubits > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a matrix-product state on {qubits} qubits"),
                hint: Some(format!("this backend stops at {MAX_QUBITS} sites")),
            });
        }
        if options.max_bond > MAX_BOND {
            return Err(QError::Unsupported {
                what: format!("a bond dimension of {}", options.max_bond),
                hint: Some(format!(
                    "the dense Jacobi decomposition stops at a bond dimension of {MAX_BOND}"
                )),
            });
        }
        if qubits == 0 {
            return Err(invalid(
                "mps.qubits",
                "a chain needs at least one site".into(),
            ));
        }
        if options.max_bond == 0 {
            return Err(invalid(
                "mps.max_bond",
                "a bond dimension of zero holds no state".into(),
            ));
        }
        if !(0.0..1.0).contains(&options.cutoff) {
            return Err(invalid(
                "mps.cutoff",
                format!("{} is not in [0, 1)", options.cutoff),
            ));
        }
        let site = Site {
            left: 1,
            right: 1,
            data: vec![Complex::ONE, Complex::ZERO],
        };
        Ok(Self {
            sites: vec![site; qubits],
            center: 0,
            max_bond: options.max_bond,
            cutoff: options.cutoff,
            truncation: Truncation {
                largest_bond: 1,
                ..Truncation::default()
            },
        })
    }

    /// Number of sites.
    #[must_use]
    pub fn qubits(&self) -> usize {
        self.sites.len()
    }

    /// The dimension of each of the `n − 1` bonds, left to right.
    #[must_use]
    pub fn bond_dimensions(&self) -> Vec<usize> {
        self.sites.iter().skip(1).map(|s| s.left).collect()
    }

    /// What truncation has cost so far.
    #[must_use]
    pub const fn truncation(&self) -> Truncation {
        self.truncation
    }

    fn check_qubit(&self, qubit: usize) -> Result<()> {
        if qubit >= self.sites.len() {
            return Err(invalid(
                "mps.qubit",
                format!("qubit {qubit} is outside a chain of {}", self.sites.len()),
            ));
        }
        Ok(())
    }

    /// How many of the descending singular values `s` survive the rank rule,
    /// then the cutoff, then `cap`; records what the rest weighed.
    fn truncate(&mut self, s: &[f64], cap: usize, cutoff: f64) -> Result<usize> {
        let largest = s.first().copied().unwrap_or(0.0);
        if !(largest > 0.0 && largest.is_finite()) {
            return Err(QError::Numeric {
                operation: "mps::truncate".into(),
                message: format!(
                    "the largest singular value of a block is {largest}: the state has no norm"
                ),
            });
        }
        let total = s.iter().rev().fold(0.0, |acc, x| acc + x * x);
        let mut keep = s
            .iter()
            .take_while(|&&x| x > RANK_TOLERANCE * largest)
            .count();
        let ranked = keep;
        let mut discarded = s[keep..].iter().rev().fold(0.0, |acc, x| acc + x * x);
        while keep > 1 && discarded + s[keep - 1] * s[keep - 1] <= cutoff * total {
            keep -= 1;
            discarded += s[keep] * s[keep];
        }
        if keep > cap {
            keep = cap;
        }
        // Summed from the smallest, so the small terms are not absorbed.
        let weight = s[keep..].iter().rev().fold(0.0, |acc, x| acc + x * x);
        self.truncation.discarded_weight += weight;
        self.truncation.error_norm_bound += weight.sqrt();
        if keep < ranked {
            self.truncation.truncations += 1;
        }
        self.truncation.largest_bond = self.truncation.largest_bond.max(keep);
        Ok(keep)
    }

    /// Move the orthogonality centre one site to the right.
    fn shift_right(&mut self, ctx: &Ctx) -> Result<()> {
        let c = self.center;
        let (rows, cols) = (2 * self.sites[c].left, self.sites[c].right);
        let d = svd(ctx, &self.sites[c].data, rows, cols)?;
        let keep = self.truncate(&d.s, usize::MAX, 0.0)?;
        let mut left = vec![Complex::ZERO; rows * keep];
        for r in 0..rows {
            left[r * keep..(r + 1) * keep].copy_from_slice(&d.u[r * d.k..r * d.k + keep]);
        }
        let mut carry = vec![Complex::ZERO; keep * cols];
        for m in 0..keep {
            for x in 0..cols {
                carry[m * cols + x] = d.vh[m * cols + x].scale(d.s[m]);
            }
        }
        let next = &self.sites[c + 1];
        let data = matmul(&carry, &next.data, keep, cols, 2 * next.right);
        self.sites[c + 1] = Site {
            left: keep,
            right: next.right,
            data,
        };
        self.sites[c].right = keep;
        self.sites[c].data = left;
        self.center = c + 1;
        Ok(())
    }

    /// Move the orthogonality centre one site to the left.
    fn shift_left(&mut self, ctx: &Ctx) -> Result<()> {
        let c = self.center;
        let (rows, cols) = (self.sites[c].left, 2 * self.sites[c].right);
        let d = svd(ctx, &self.sites[c].data, rows, cols)?;
        let keep = self.truncate(&d.s, usize::MAX, 0.0)?;
        let right = d.vh[..keep * cols].to_vec();
        let mut carry = vec![Complex::ZERO; rows * keep];
        for r in 0..rows {
            for m in 0..keep {
                carry[r * keep + m] = d.u[r * d.k + m].scale(d.s[m]);
            }
        }
        let previous = &self.sites[c - 1];
        let data = matmul(&previous.data, &carry, 2 * previous.left, rows, keep);
        self.sites[c - 1] = Site {
            left: previous.left,
            right: keep,
            data,
        };
        self.sites[c].left = keep;
        self.sites[c].data = right;
        self.center = c - 1;
        Ok(())
    }

    fn move_center(&mut self, ctx: &Ctx, target: usize) -> Result<()> {
        while self.center < target {
            self.shift_right(ctx)?;
        }
        while self.center > target {
            self.shift_left(ctx)?;
        }
        Ok(())
    }

    fn one_site(&mut self, qubit: usize, m: [Complex; 4]) {
        let site = &mut self.sites[qubit];
        let right = site.right;
        for pair in site.data.chunks_mut(2 * right) {
            let (zero, one) = pair.split_at_mut(right);
            for (a, b) in zero.iter_mut().zip(one.iter_mut()) {
                let (p, q) = (*a, *b);
                *a = m[0] * p + m[1] * q;
                *b = m[2] * p + m[3] * q;
            }
        }
    }

    /// Apply a 4×4 gate, over the local index `s_j·2 + s_{j+1}`, to sites `j`
    /// and `j + 1`, leaving the centre on `j + 1` when `land_right` and on `j`
    /// otherwise.
    fn two_site(
        &mut self,
        ctx: &Ctx,
        j: usize,
        gate: &[Complex; 16],
        land_right: bool,
    ) -> Result<()> {
        self.move_center(ctx, if self.center <= j { j } else { j + 1 })?;
        let (dl, dm, dr) = (
            self.sites[j].left,
            self.sites[j].right,
            self.sites[j + 1].right,
        );
        let (rows, cols) = (2 * dl, 2 * dr);
        // The block, the decomposition's working copy and its three factors.
        let block = u64::try_from(rows * cols * size_of::<Complex>()).unwrap_or(u64::MAX);
        let _memory = Reservation::new(ctx, block.saturating_mul(5))?;
        let mut theta = matmul(&self.sites[j].data, &self.sites[j + 1].data, rows, dm, cols);
        for l in 0..dl {
            for r in 0..dr {
                let at = |a: usize, b: usize| (l * 2 + a) * cols + b * dr + r;
                let old = [
                    theta[at(0, 0)],
                    theta[at(0, 1)],
                    theta[at(1, 0)],
                    theta[at(1, 1)],
                ];
                for (row, new) in gate.chunks(4).enumerate() {
                    theta[at(row >> 1, row & 1)] =
                        new[0] * old[0] + new[1] * old[1] + new[2] * old[2] + new[3] * old[3];
                }
            }
        }
        let d = svd(ctx, &theta, rows, cols)?;
        let record = self.truncation;
        let keep = self.truncate(&d.s, self.max_bond, self.cutoff)?;
        // The chain is the caller's to keep, so its size after this update is
        // admitted against the budget, not held against it; a refusal leaves
        // the tensors and the truncation record as they were.
        let replaced = self.sites[j].data.len() + self.sites[j + 1].data.len();
        let entries = self.sites.iter().map(|s| s.data.len()).sum::<usize>() - replaced
            + (rows + cols) * keep;
        let bytes = u64::try_from(entries * size_of::<Complex>()).unwrap_or(u64::MAX);
        if bytes >= MemoryBudget::THRESHOLD
            && let Err(refusal) = ctx.memory().check(bytes)
        {
            self.truncation = record;
            return Err(refusal);
        }
        let mut left = vec![Complex::ZERO; rows * keep];
        let mut right = vec![Complex::ZERO; keep * cols];
        for r in 0..rows {
            for m in 0..keep {
                let u = d.u[r * d.k + m];
                left[r * keep + m] = if land_right { u } else { u.scale(d.s[m]) };
            }
        }
        for m in 0..keep {
            for x in 0..cols {
                let v = d.vh[m * cols + x];
                right[m * cols + x] = if land_right { v.scale(d.s[m]) } else { v };
            }
        }
        self.sites[j] = Site {
            left: dl,
            right: keep,
            data: left,
        };
        self.sites[j + 1] = Site {
            left: keep,
            right: dr,
            data: right,
        };
        self.center = if land_right { j + 1 } else { j };
        Ok(())
    }

    /// Apply a 4×4 gate, over the local index `first·2 + second`, to any two
    /// distinct qubits, bringing them together with swaps if they are apart.
    fn two_qubit(
        &mut self,
        ctx: &Ctx,
        first: usize,
        second: usize,
        gate: &[Complex; 16],
    ) -> Result<()> {
        let (lo, hi, gate) = if first < second {
            (first, second, *gate)
        } else {
            (second, first, exchange_operands(gate))
        };
        let swap = two_qubit_matrix(Gate::Swap).ok_or_else(|| internal("swap has no matrix"))?;
        for j in (lo + 1..hi).rev() {
            ctx.check_cancelled()?;
            self.two_site(ctx, j, &swap, false)?;
        }
        self.two_site(ctx, lo, &gate, true)?;
        for j in lo + 1..hi {
            ctx.check_cancelled()?;
            self.two_site(ctx, j, &swap, true)?;
        }
        Ok(())
    }

    /// Apply one gate.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a wrong operand count, an operand outside
    /// the chain, a repeated operand or a non-finite angle;
    /// [`QError::Numeric`] if a decomposition fails or the state has lost its
    /// norm; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn apply_gate(&mut self, ctx: &Ctx, gate: Gate, qubits: &[usize]) -> Result<()> {
        if qubits.len() != gate.arity() {
            return Err(invalid(
                "mps.gate",
                format!(
                    "{} takes {} qubits, {} given",
                    gate.name(),
                    gate.arity(),
                    qubits.len()
                ),
            ));
        }
        for (i, &q) in qubits.iter().enumerate() {
            self.check_qubit(q)?;
            if qubits[..i].contains(&q) {
                return Err(invalid(
                    "mps.gate",
                    format!("{} names qubit {q} twice", gate.name()),
                ));
            }
        }
        if gate.angle().is_some_and(|t| !t.is_finite()) {
            return Err(invalid(
                "mps.gate",
                format!("{} has a non-finite angle", gate.name()),
            ));
        }
        match (gate, qubits) {
            (Gate::Ccz, &[a, b, c]) => self.doubly_controlled_z(ctx, a, b, c),
            (Gate::Ccx, &[a, b, t]) => {
                let h = Gate::H
                    .matrix()
                    .ok_or_else(|| internal("h has no matrix"))?;
                self.one_site(t, h);
                self.doubly_controlled_z(ctx, a, b, t)?;
                self.one_site(t, h);
                Ok(())
            }
            (two, &[a, b]) => {
                let m = two_qubit_matrix(two)
                    .ok_or_else(|| internal("a two-qubit gate has no matrix"))?;
                self.two_qubit(ctx, a, b, &m)
            }
            (one, &[q]) => {
                let m = one
                    .matrix()
                    .ok_or_else(|| internal("a one-qubit gate has no matrix"))?;
                self.one_site(q, m);
                Ok(())
            }
            _ => Err(internal("a gate reached the chain unvalidated")),
        }
    }

    /// `Ccz` as `CS(b,c) · CX(a,b) · CS†(b,c) · CX(a,b) · CS(a,c)`: the
    /// controlled-`V` construction with `V = S`, `V² = Z`.
    fn doubly_controlled_z(&mut self, ctx: &Ctx, a: usize, b: usize, c: usize) -> Result<()> {
        let cx = two_qubit_matrix(Gate::Cx).ok_or_else(|| internal("cx has no matrix"))?;
        let cs = controlled_phase(Complex::I);
        let cs_dagger = controlled_phase(-Complex::I);
        self.two_qubit(ctx, b, c, &cs)?;
        self.two_qubit(ctx, a, b, &cx)?;
        self.two_qubit(ctx, b, c, &cs_dagger)?;
        self.two_qubit(ctx, a, b, &cx)?;
        self.two_qubit(ctx, a, c, &cs)
    }

    /// Multiply the state by `e^{iφ}`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite phase.
    pub fn apply_global_phase(&mut self, phase: f64) -> Result<()> {
        if !phase.is_finite() {
            return Err(invalid(
                "mps.global_phase",
                format!("{phase} is not finite"),
            ));
        }
        if phase == 0.0 {
            return Ok(());
        }
        let (s, c) = phase.sin_cos();
        let factor = Complex::new(c, s);
        if let Some(site) = self.sites.get_mut(self.center) {
            for z in &mut site.data {
                *z = factor * *z;
            }
        }
        Ok(())
    }

    /// Measure `qubit` in the computational basis, collapsing the state.
    /// Consumes one draw; the surviving branch is rescaled to the squared
    /// norm the state had before.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the chain;
    /// [`QError::Numeric`] if the state has no weight on the outcome drawn or
    /// a decomposition fails; [`QError::Cancelled`].
    pub fn measure(&mut self, ctx: &Ctx, qubit: usize, rng: &mut SplitMix64) -> Result<bool> {
        self.check_qubit(qubit)?;
        let draw = rng.next_f64();
        self.move_center(ctx, qubit)?;
        let site = &mut self.sites[qubit];
        let right = site.right;
        let mut weight = [0.0, 0.0];
        for pair in site.data.chunks(2 * right) {
            let (zero, one) = pair.split_at(right);
            weight[0] += zero.iter().fold(0.0, |acc, z| acc + z.norm_sqr());
            weight[1] += one.iter().fold(0.0, |acc, z| acc + z.norm_sqr());
        }
        let total = weight[0] + weight[1];
        let outcome = draw * total < weight[1];
        let kept = weight[usize::from(outcome)];
        if !(kept > 0.0 && total.is_finite()) {
            return Err(QError::Numeric {
                operation: "mps::measure".into(),
                message: format!(
                    "the state has weight {kept} on the outcome drawn out of a squared \
                     norm of {total}"
                ),
            });
        }
        let scale = (total / kept).sqrt();
        for pair in site.data.chunks_mut(2 * right) {
            let (zero, one) = pair.split_at_mut(right);
            let (survivor, other) = if outcome { (one, zero) } else { (zero, one) };
            for z in survivor.iter_mut() {
                *z = z.scale(scale);
            }
            other.fill(Complex::ZERO);
        }
        Ok(outcome)
    }

    /// Return `qubit` to `|0⟩`: a measurement, then an `X` if it read `1`.
    /// Consumes one draw and returns the outcome that was discarded.
    ///
    /// # Errors
    /// As [`Self::measure`].
    pub fn reset(&mut self, ctx: &Ctx, qubit: usize, rng: &mut SplitMix64) -> Result<bool> {
        let outcome = self.measure(ctx, qubit, rng)?;
        if outcome {
            self.one_site(qubit, pauli_matrix(Pauli::X));
        }
        Ok(outcome)
    }

    /// `⟨φ|O₀ ⊗ O₁ ⊗ …|φ⟩` by contracting the chain from the left, with
    /// `operator(j)` the 2×2 matrix on site `j`. Uses no canonical-form
    /// assumption, so it is also the check on that bookkeeping.
    fn bilinear(&self, ctx: &Ctx, operator: impl Fn(usize) -> [Complex; 4]) -> Result<Complex> {
        // E[l, l'] with l from the bra, l' from the ket.
        let mut env = vec![Complex::ONE];
        for (j, site) in self.sites.iter().enumerate() {
            ctx.check_cancelled()?;
            let (dl, dr) = (site.left, site.right);
            // T[l, s', r'] = Σ_{l'} E[l, l'] · A[l', s', r'].
            let ket = matmul(&env, &site.data, dl, dl, 2 * dr);
            let o = operator(j);
            let mut next = vec![Complex::ZERO; dr * dr];
            for l in 0..dl {
                let t0 = &ket[(l * 2) * dr..(l * 2 + 1) * dr];
                let t1 = &ket[(l * 2 + 1) * dr..(l * 2 + 2) * dr];
                for s in 0..2 {
                    let bra = &site.data[(l * 2 + s) * dr..(l * 2 + s + 1) * dr];
                    let (o0, o1) = (o[s * 2], o[s * 2 + 1]);
                    for (b, out_row) in bra.iter().zip(next.chunks_mut(dr)) {
                        let b = b.conj();
                        for ((out, x0), x1) in out_row.iter_mut().zip(t0).zip(t1) {
                            *out += b * (o0 * *x0 + o1 * *x1);
                        }
                    }
                }
            }
            env = next;
        }
        env.first()
            .copied()
            .ok_or_else(|| internal("the contraction of a chain left no scalar"))
    }

    /// `⟨φ|φ⟩`, by full contraction of the chain.
    ///
    /// # Errors
    /// [`QError::Cancelled`].
    pub fn norm_squared(&self, ctx: &Ctx) -> Result<f64> {
        Ok(self.bilinear(ctx, |_| pauli_matrix(Pauli::I))?.re)
    }

    /// `⟨φ|P|φ⟩` for one Pauli string — the bilinear form of the stored
    /// tensors, **not** divided by `⟨φ|φ⟩`. A string of `qemicore_ops`
    /// addresses the first 64 sites; it is the identity on the rest.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a string that acts outside the chain;
    /// [`QError::Cancelled`].
    pub fn expectation(&self, ctx: &Ctx, string: &PauliString) -> Result<f64> {
        let n = self.sites.len();
        if n < 64 && (string.x | string.z) >> n != 0 {
            return Err(invalid(
                "mps.pauli",
                format!("the Pauli string acts outside a chain of {n} qubits"),
            ));
        }
        let value = self.bilinear(ctx, |j| {
            pauli_matrix(if j < 64 { string.at(j) } else { Pauli::I })
        })?;
        Ok(value.re)
    }

    /// `Σ c_k ⟨φ|P_k|φ⟩` for a Pauli sum, terms in the sum's canonical order.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the sum is declared on a different number
    /// of qubits or a term acts outside the chain; [`QError::Cancelled`].
    pub fn expectation_sum(&self, ctx: &Ctx, sum: &PauliSum) -> Result<Complex> {
        if sum.qubits() != self.sites.len() {
            return Err(invalid(
                "mps.pauli_sum",
                format!(
                    "the operator is declared on {} qubits and the chain has {}",
                    sum.qubits(),
                    self.sites.len()
                ),
            ));
        }
        let mut total = Complex::ZERO;
        for (string, coefficient) in sum.terms() {
            total += *coefficient * Complex::real(self.expectation(ctx, string)?);
        }
        Ok(total)
    }

    /// The amplitude `⟨s₀ s₁ …|φ⟩` of one basis state, `bits[j]` the value of
    /// qubit `j`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] unless one bit is given per site.
    pub fn amplitude(&self, bits: &[bool]) -> Result<Complex> {
        if bits.len() != self.sites.len() {
            return Err(invalid(
                "mps.bits",
                format!(
                    "{} bits given for a chain of {}",
                    bits.len(),
                    self.sites.len()
                ),
            ));
        }
        let mut row = vec![Complex::ONE];
        for (site, &bit) in self.sites.iter().zip(bits) {
            row = contract_bit(&row, site, bit);
        }
        row.first()
            .copied()
            .ok_or_else(|| internal("the contraction of a chain left no scalar"))
    }

    /// All `2^n` amplitudes, indexed by basis state, for a chain of at most
    /// [`DENSE_MAX_QUBITS`] sites.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above that; [`QError::MemoryExceeded`] when
    /// twice the sixteen bytes per amplitude do not fit the budget;
    /// [`QError::Cancelled`].
    pub fn amplitudes(&self, ctx: &Ctx) -> Result<Vec<Complex>> {
        let n = self.sites.len();
        if n > DENSE_MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("the dense expansion of a chain of {n} qubits"),
                hint: Some(format!("it stops at {DENSE_MAX_QUBITS} qubits")),
            });
        }
        let bytes = u64::try_from((1usize << n) * size_of::<Complex>()).unwrap_or(u64::MAX);
        let _memory = Reservation::new(ctx, bytes.saturating_mul(2))?;
        // psi[index, r] over the first k sites, index the low k bits.
        let mut psi = vec![Complex::ONE];
        let mut states = 1usize;
        for site in &self.sites {
            ctx.check_cancelled()?;
            let (dl, dr) = (site.left, site.right);
            let mut next = vec![Complex::ZERO; 2 * states * dr];
            for index in 0..states {
                let row = &psi[index * dl..(index + 1) * dl];
                for s in 0..2 {
                    let out = &mut next[(index + s * states) * dr..(index + s * states + 1) * dr];
                    for (l, x) in row.iter().enumerate() {
                        let a = &site.data[(l * 2 + s) * dr..(l * 2 + s + 1) * dr];
                        for (o, y) in out.iter_mut().zip(a) {
                            *o += *x * *y;
                        }
                    }
                }
            }
            psi = next;
            states *= 2;
        }
        Ok(psi)
    }

    /// Draw `shots` basis states from `|φ|²/⟨φ|φ⟩`, without disturbing the
    /// state: one draw per site per shot, each qubit sampled from its
    /// distribution conditional on the qubits before it. `result[k][j]` is
    /// qubit `j` of shot `k`.
    ///
    /// # Errors
    /// [`QError::Numeric`] for a state without norm or a failed
    /// decomposition; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
    pub fn sample(&self, ctx: &Ctx, shots: usize, seed: u64) -> Result<Vec<Vec<bool>>> {
        // With the centre on site 0 every site to the right of the one being
        // sampled is right-canonical, so the norm of the partial contraction
        // is the marginal probability.
        let mut chain = self.clone();
        chain.move_center(ctx, 0)?;
        let bytes = u64::try_from(shots.saturating_mul(chain.sites.len())).unwrap_or(u64::MAX);
        let _memory = Reservation::new(ctx, bytes)?;
        let mut rng = SplitMix64::new(seed);
        let mut out = Vec::with_capacity(shots);
        for _ in 0..shots {
            ctx.check_cancelled()?;
            let mut row = vec![Complex::ONE];
            let mut bits = Vec::with_capacity(chain.sites.len());
            for site in &chain.sites {
                let branches = [
                    contract_bit(&row, site, false),
                    contract_bit(&row, site, true),
                ];
                let weight = branches
                    .each_ref()
                    .map(|b| b.iter().fold(0.0, |acc, z| acc + z.norm_sqr()));
                let total = weight[0] + weight[1];
                let bit = rng.next_f64() * total < weight[1];
                let kept = weight[usize::from(bit)];
                if !(kept > 0.0 && total.is_finite()) {
                    return Err(QError::Numeric {
                        operation: "mps::sample".into(),
                        message: format!("a conditional distribution has weight {kept} of {total}"),
                    });
                }
                let scale = 1.0 / kept.sqrt();
                let [zero, one] = branches;
                row = if bit { one } else { zero };
                for z in &mut row {
                    *z = z.scale(scale);
                }
                bits.push(bit);
            }
            out.push(bits);
        }
        Ok(out)
    }
}

/// `row · A[·, bit, ·]`: the partial contraction extended by one site.
fn contract_bit(row: &[Complex], site: &Site, bit: bool) -> Vec<Complex> {
    let dr = site.right;
    let s = usize::from(bit);
    let mut out = vec![Complex::ZERO; dr];
    for (l, x) in row.iter().enumerate() {
        let a = &site.data[(l * 2 + s) * dr..(l * 2 + s + 1) * dr];
        for (o, y) in out.iter_mut().zip(a) {
            *o += *x * *y;
        }
    }
    out
}

/// Execute `circuit` from `|0…0⟩` as a matrix-product state.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_QUBITS`] or [`MAX_BOND`];
/// [`QError::InvalidInput`] for a circuit on no qubits, a zero bond cap or a
/// cutoff outside `[0, 1)`; [`QError::Numeric`] if a decomposition fails to converge or the state
/// loses its norm; [`QError::MemoryExceeded`]; [`QError::Cancelled`], checked
/// before every instruction and inside every decomposition.
pub fn run(ctx: &Ctx, circuit: &Circuit, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    let mut state = Mps::zero(circuit.qubits(), options)?;
    let mut rng = SplitMix64::new(options.seed.unwrap_or_else(|| ctx.seed()));
    let mut clbits = vec![false; circuit.clbits()];
    let (mut measurements, mut resets) = (0, 0);
    for instruction in circuit.instructions() {
        ctx.check_cancelled()?;
        match instruction {
            Instruction::Gate {
                gate,
                qubits,
                condition,
            } => {
                if condition.is_none_or(|c| clbits[c]) {
                    state.apply_gate(ctx, *gate, qubits)?;
                }
            }
            Instruction::Measure { qubit, clbit } => {
                clbits[*clbit] = state.measure(ctx, *qubit, &mut rng)?;
                measurements += 1;
            }
            Instruction::Reset { qubit } => {
                state.reset(ctx, *qubit, &mut rng)?;
                resets += 1;
            }
        }
    }
    state.apply_global_phase(circuit.global_phase())?;
    let truncation = state.truncation();
    Ok(Output {
        state,
        clbits,
        measurements,
        resets,
        truncation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 4×4 matrices against the statevector backend's action on the four
    /// basis states of two qubits, with the first operand on qubit 1 so that
    /// the local index `first·2 + second` is the basis-state index.
    #[test]
    fn two_qubit_matrices_match_the_statevector_backend() {
        let ctx = Ctx::new();
        for gate in [Gate::Cx, Gate::Cy, Gate::Cz, Gate::Swap] {
            let m = two_qubit_matrix(gate).unwrap();
            for input in 0..4 {
                let mut state = crate::statevector::Statevector::basis(&ctx, 2, input).unwrap();
                state.apply_gate(gate, &[1, 0]).unwrap();
                for (output, amplitude) in state.amplitudes().iter().enumerate() {
                    assert_eq!(
                        m[output * 4 + input],
                        *amplitude,
                        "{gate:?} {input}→{output}"
                    );
                }
            }
            // Exchanging the operands is the same gate with the roles swapped.
            let flipped = exchange_operands(&m);
            for input in 0..4 {
                let mut state = crate::statevector::Statevector::basis(&ctx, 2, input).unwrap();
                state.apply_gate(gate, &[0, 1]).unwrap();
                for (output, amplitude) in state.amplitudes().iter().enumerate() {
                    assert_eq!(flipped[output * 4 + input], *amplitude);
                }
            }
        }
    }

    /// The canonical-form bookkeeping: the centre tensor alone carries the
    /// norm, and every tensor left of it is an isometry.
    #[test]
    fn the_chain_stays_in_mixed_canonical_form() {
        let ctx = Ctx::new();
        let mut state = Mps::zero(6, &Options::default()).unwrap();
        let mut rng = SplitMix64::new(9);
        for _ in 0..40 {
            let a = (rng.next_u64() % 6) as usize;
            let b = (a + 1 + (rng.next_u64() % 5) as usize) % 6;
            state
                .apply_gate(&ctx, Gate::Ry(rng.next_f64() * 3.0), &[a])
                .unwrap();
            state
                .apply_gate(&ctx, Gate::Rz(rng.next_f64() * 3.0), &[b])
                .unwrap();
            state.apply_gate(&ctx, Gate::Cx, &[a, b]).unwrap();
        }
        let centre = &state.sites[state.center];
        let centre_norm = centre.data.iter().fold(0.0, |acc, z| acc + z.norm_sqr());
        assert!((centre_norm - state.norm_squared(&ctx).unwrap()).abs() < 1e-12);
        assert!((centre_norm - 1.0).abs() < 1e-12);
        for site in &state.sites[..state.center] {
            let (rows, cols) = (2 * site.left, site.right);
            for i in 0..cols {
                for j in 0..cols {
                    let mut z = Complex::ZERO;
                    for r in 0..rows {
                        z += site.data[r * cols + i].conj() * site.data[r * cols + j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!((z - Complex::real(expected)).abs() < 1e-12);
                }
            }
        }
    }
}
