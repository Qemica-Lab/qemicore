//! Purification of measured reduced density matrices, and symmetry
//! postselection of measured determinants.
//!
//! # The problem
//!
//! An estimated two-particle matrix is the true one plus shot noise, and
//! the noise does not respect what a density matrix of `N` fermions must
//! satisfy. [`crate::rdm::checks`] reports the violations. This module
//! removes them: it returns the matrix nearest the measured one — in the
//! norm stated below — that meets a set of necessary N-representability
//! conditions exactly or to a stated residual.
//!
//! # The conditions
//!
//! With `Γ[i,j,k,l] = ⟨a†_i a†_k a_l a_j⟩` over spin orbitals and
//! `d_ij = ⟨a†_i a_j⟩`:
//!
//! - **Hermiticity**, `Γ[j,i,l,k] = conj Γ[i,j,k,l]`, and **antisymmetry**
//!   under `i ↔ k` and under `j ↔ l`.
//! - **Particle number and `S_z`**: an eigenstate of `N_α` and `N_β` has
//!   `Γ[i,j,k,l] = 0` unless the creators `i, k` and the annihilators
//!   `j, l` hold the same number of α spins, and its pair traces are
//!   fixed: `Σ Γ[i,i,k,k]` is `N_α(N_α − 1)` over α pairs,
//!   `N_β(N_β − 1)` over β pairs and `2 N_α N_β` over mixed pairs. With
//!   [`Options::spin_blocks`] off only the total `N(N − 1)` is imposed.
//! - **Contraction**: the one-particle matrix is the partial trace,
//!   `d_ij = Σ_k Γ[i,j,k,k] / (N − 1)`. It is imposed by construction: the
//!   one-particle matrix returned *is* that contraction.
//! - **D**: `Γ` as a matrix from pairs `(j,l)` to pairs `(i,k)` is positive
//!   semidefinite — it is the Gram matrix of the states `a_l a_j|ψ⟩`.
//! - **Q**: the two-hole matrix `Q[i,j,k,l] = ⟨a_j a_l a†_k a†_i⟩`, a
//!   linear function of `Γ`, is positive semidefinite in the same layout:
//!
//!   ```text
//!   Q[i,j,k,l] = Γ[i,j,k,l] + δ_ij δ_kl − δ_il δ_jk
//!              − δ_kl d_ij + δ_il d_kj + δ_jk d_il − δ_ij d_kl.
//!   ```
//! - **G**: the particle–hole matrix `G[i,j,k,l] = ⟨a†_i a_j a†_k a_l⟩ =
//!   Γ[i,j,k,l] + δ_jk d_il`, as a matrix from pairs `(i,j)` to pairs
//!   `(l,k)`, is positive semidefinite.
//!
//! These are the two-positivity ("DQG") conditions of Garrod and Percus
//! and of Coleman. They are necessary and not sufficient: a matrix that
//! meets them need not come from any state, and the energy of the
//! Hamiltonian minimised over them is a lower bound to the ground energy.
//! The bounds `0 ≤ d ≤ 1` on the one-particle matrix follow from D and Q
//! with the contraction and are not imposed separately.
//!
//! # The projection
//!
//! The constraints are two sets in the space of triples `(D, Q, G)` of
//! tensors: the cone `C` of triples whose three matrices are positive
//! semidefinite, and the affine set `A` of triples that are the D, Q and G
//! matrices of one `Γ` with the symmetries and traces above. Both have
//! exact projections in the Frobenius norm of the triple. Onto `C`, each
//! matrix is diagonalised and its negative eigenvalues set to zero. Onto
//! `A`, the `Γ` minimising `‖Γ − D‖² + ‖Q(Γ) − Q‖² + ‖G(Γ) − G‖²` over the
//! symmetric, trace-fixed matrices solves a linear system with the
//! positive definite operator `1 + L_Q†L_Q + L_G†L_G` (`L` the linear part
//! of each map), by conjugate gradients.
//!
//! The two projections are combined by the alternating direction method
//! of multipliers on the problem "the point of `A ∩ C` *nearest* the
//! starting triple", not merely some point of it: the limit is
//!
//! ```text
//! argmin  ‖Γ − Γ₀‖² + ‖Q(Γ) − Q(Γ₀)‖² + ‖G(Γ) − G(Γ₀)‖²
//! ```
//!
//! over matrices meeting every condition, with `Γ₀` the measured matrix
//! after its symmetries and traces are imposed. With `X` the triple of the
//! current `Γ`, `Z` a point of the cone and `U` the scaled multiplier of
//! `X = Z`, one step is `Z ← P_C(X + U)`, `U ← U + X − Z`,
//! `X ← P_A((X₀ + ρ(Z − U))/(1 + ρ))`. At penalty `ρ = 1` this is
//! Dykstra's alternating projection; the penalty used is larger, which
//! reaches a given feasibility in fewer steps. No semidefinite program is
//! solved. The iteration stops when `‖X − Z‖` is within
//! [`Options::tolerance`]; the smallest eigenvalues of the three matrices
//! before and after are returned, and a run that stops at
//! [`Options::max_iterations`] says so and is not an error. The matrix
//! returned is always a point of `A` — its symmetries, traces and
//! contraction are exact — and it is its positivity that is met to the
//! residual. For the matrix of a pure state the constraints meet at a
//! boundary and the residual falls slowly, roughly as the inverse square
//! root of the step count on the systems tried.
//!
//! # What purification does and does not give
//!
//! The purified matrix is physical in the sense of the conditions and is
//! closer to the true one in the Frobenius norm, because noise components
//! that point out of the feasible set are removed. It is a *biased*
//! estimate: the projection is nonlinear, so the standard errors of the
//! measured components do not transfer, and an energy contracted from it
//! has no closed-form error bar. [`crate::bootstrap`] over the shots is
//! the error statement that fits.
//!
//! The bias has a sign for a ground state. The ground energy is the
//! minimum of the energy over states, the feasible set is convex, and
//! noise that would lower the energy below what the conditions allow is
//! the noise the projection removes, while noise that raises it stays.
//! The purified energy of a ground state is therefore too high on
//! average, by an amount that falls with the shot noise at the same rate
//! as the statistical error and so is never negligible beside it. A
//! matrix nearer the truth does not imply an energy nearer the truth:
//! whether the purified energy is the better estimate depends on the
//! system and is measured, not assumed (the method card gives the
//! figures). Where the measured matrix carries a *systematic* error that
//! leaves the feasible set — a readout error that changes the particle
//! number, for one — the projection removes an error the raw estimate
//! keeps at every number of shots.
//!
//! # The one-particle matrix alone
//!
//! [`one_body`] projects a measured one-particle matrix on its own:
//! [`OneBodyRule::Ensemble`] onto `0 ≤ D ≤ 1` with `tr D_σ = N_σ` in each
//! spin block, the exact Frobenius projection (eigenvalues onto the capped
//! simplex); [`OneBodyRule::Idempotent`] by McWeeny's iteration
//! `D ← 3D² − 2D³` to a projector, which is right only for a single
//! determinant and is refused when the result is not a projector of the
//! stated rank.
//!
//! # Postselection
//!
//! [`postselect`] keeps, of a table of measured determinants, those with
//! `N_α` electrons on the α qubits and `N_β` on the β qubits. It applies
//! to computational-basis outcomes of a state that should lie in one
//! sector — the samples of [`crate::sample_diagonalisation`] — and not to
//! the rotated outcomes of a Pauli group, which do not measure the particle
//! number.
//!
//! # Determinism
//!
//! Serial, with no random number.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_corr::casci::Sector;
use qemicore_ops::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;
use qemicore_tensor::workspace::Reservation;

use crate::rdm::{MAX_SPIN_ORBITALS, OneRdm, TwoRdm};

/// Default of [`Options::tolerance`].
pub const DEFAULT_TOLERANCE: f64 = 1e-6;

/// Default of [`Options::max_iterations`].
pub const DEFAULT_MAX_ITERATIONS: usize = 500;

/// Relative residual at which the conjugate-gradient solve of the affine
/// projection stops.
const CG_TOLERANCE: f64 = 1e-13;

/// The penalty of the splitting.
const PENALTY: f64 = 10.0;

/// A right-hand side of the affine projection smaller than this fraction
/// of the point projected is rounding, and no correction is solved for.
const CG_ROUNDING: f64 = 1e-13;

/// Most conjugate-gradient steps one affine projection takes.
const CG_MAX_STEPS: usize = 500;

/// Most McWeeny steps [`one_body`] takes.
const MCWEENY_MAX_STEPS: usize = 100;

/// Largest deviation from idempotency, and of the trace from the electron
/// count, at which a McWeeny iteration is accepted.
pub const IDEMPOTENCY_TOLERANCE: f64 = 1e-10;

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("purification.{field}"),
        message,
    }
}

/// Which positivity conditions are imposed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conditions {
    /// The two-hole matrix `Q`.
    pub q: bool,
    /// The particle–hole matrix `G`.
    pub g: bool,
}

impl Default for Conditions {
    fn default() -> Self {
        Self { q: true, g: true }
    }
}

/// How to purify.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The particle numbers the matrix is to describe.
    pub sector: Sector,
    /// Whether the `S_z` block structure and the three pair traces are
    /// imposed, or the total trace only.
    pub spin_blocks: bool,
    /// The positivity conditions beside `D`, which is always imposed.
    pub conditions: Conditions,
    /// Most alternations.
    pub max_iterations: usize,
    /// The Frobenius distance between the two projections at which the
    /// iteration stops.
    pub tolerance: f64,
}

impl Options {
    /// Every condition for `sector`, with the default limits.
    #[must_use]
    pub fn new(sector: Sector) -> Self {
        Self {
            sector,
            spin_blocks: true,
            conditions: Conditions::default(),
            max_iterations: DEFAULT_MAX_ITERATIONS,
            tolerance: DEFAULT_TOLERANCE,
        }
    }
}

/// The smallest eigenvalue of each positivity matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Positivity {
    /// Of `Γ` over pairs; at least zero for a state.
    pub d: f64,
    /// Of the two-hole matrix.
    pub q: f64,
    /// Of the particle–hole matrix.
    pub g: f64,
}

/// A purified pair of matrices and what the iteration did.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The contraction of `two`: `D[i,j] = ⟨a†_j a_i⟩`.
    pub one: OneRdm,
    /// The purified two-particle matrix.
    pub two: TwoRdm,
    /// Alternations taken.
    pub iterations: usize,
    /// Whether the two projections agreed to the tolerance.
    pub converged: bool,
    /// The Frobenius distance between the two projections at the end.
    pub residual: f64,
    /// The Frobenius norm of `two` minus the matrix given.
    pub change: f64,
    /// The smallest eigenvalues of the matrix given, after only its
    /// symmetries and traces were imposed.
    pub before: Positivity,
    /// The smallest eigenvalues of the matrix returned.
    pub after: Positivity,
}

/// Index arithmetic of an `n⁴` tensor.
#[derive(Clone, Copy)]
struct Shape {
    n: usize,
}

impl Shape {
    const fn at(self, i: usize, j: usize, k: usize, l: usize) -> usize {
        ((i * self.n + j) * self.n + k) * self.n + l
    }

    const fn len(self) -> usize {
        self.n * self.n * self.n * self.n
    }
}

/// The sets a matrix is projected onto.
struct Frame {
    shape: Shape,
    sector: Sector,
    spin_blocks: bool,
    conditions: Conditions,
}

fn real_dot(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |acc, (x, y)| acc + x.re * y.re + x.im * y.im)
}

fn axpy(target: &mut [Complex], factor: f64, source: &[Complex]) {
    for (t, s) in target.iter_mut().zip(source) {
        *t += s.scale(factor);
    }
}

fn difference(a: &[Complex], b: &[Complex]) -> Vec<Complex> {
    a.iter().zip(b).map(|(x, y)| *x - *y).collect()
}

/// Which trace block the pair of creators `(i, k)` belongs to: 0 for two
/// α spins, 1 for two β, 2 for one of each.
const fn block(i: usize, k: usize) -> usize {
    match (i % 2, k % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

impl Frame {
    fn electrons(&self) -> usize {
        self.sector.alpha + self.sector.beta
    }

    /// `1/(N − 1)`.
    fn contraction_factor(&self) -> f64 {
        1.0 / (self.electrons() as f64 - 1.0)
    }

    /// The trace each block must have.
    fn targets(&self) -> [f64; 3] {
        let (a, b) = (self.sector.alpha as f64, self.sector.beta as f64);
        if self.spin_blocks {
            [a * (a - 1.0), b * (b - 1.0), 2.0 * a * b]
        } else {
            let n = a + b;
            [n * (n - 1.0), 0.0, 0.0]
        }
    }

    const fn block_of(&self, i: usize, k: usize) -> usize {
        if self.spin_blocks { block(i, k) } else { 0 }
    }

    /// The orthogonal projection onto the tensors that are Hermitian,
    /// antisymmetric and — with spin blocks — conserve `S_z`.
    fn symmetrise(&self, t: &[Complex]) -> Vec<Complex> {
        let Shape { n } = self.shape;
        let s = self.shape;
        let mut out = vec![Complex::ZERO; s.len()];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        if self.spin_blocks && (i % 2 + k % 2) != (j % 2 + l % 2) {
                            continue;
                        }
                        let mut total = Complex::ZERO;
                        for (a, b, c, d, sign) in [
                            (i, j, k, l, 1.0),
                            (k, j, i, l, -1.0),
                            (i, l, k, j, -1.0),
                            (k, l, i, j, 1.0),
                        ] {
                            total += (t[s.at(a, b, c, d)] + t[s.at(b, a, d, c)].conj()).scale(sign);
                        }
                        out[s.at(i, j, k, l)] = total.scale(0.125);
                    }
                }
            }
        }
        out
    }

    /// The trace of each block.
    fn traces(&self, t: &[Complex]) -> [f64; 3] {
        let Shape { n } = self.shape;
        let mut out = [0.0; 3];
        for i in 0..n {
            for k in 0..n {
                out[self.block_of(i, k)] += t[self.shape.at(i, i, k, k)].re;
            }
        }
        out
    }

    /// Add `amount[b]` times the antisymmetrised identity of block `b`,
    /// normalised to unit trace, to a symmetric tensor: the orthogonal
    /// move that changes the block traces by `amount` and nothing else.
    fn shift_traces(&self, t: &mut [Complex], amount: [f64; 3]) {
        let Shape { n } = self.shape;
        let mut pairs = [0.0; 3];
        for i in 0..n {
            for k in 0..n {
                if i != k {
                    pairs[self.block_of(i, k)] += 1.0;
                }
            }
        }
        for i in 0..n {
            for k in 0..n {
                if i == k {
                    continue;
                }
                let b = self.block_of(i, k);
                if pairs[b] == 0.0 {
                    continue;
                }
                let step = Complex::real(amount[b] / pairs[b]);
                t[self.shape.at(i, i, k, k)] += step;
                t[self.shape.at(i, k, k, i)] += step.scale(-1.0);
            }
        }
    }

    /// The projection onto the symmetric tensors with every block trace
    /// zero: the directions the affine set allows.
    fn tangent(&self, t: &[Complex]) -> Vec<Complex> {
        let mut out = self.symmetrise(t);
        let traces = self.traces(&out);
        self.shift_traces(&mut out, traces.map(|v| -v));
        out
    }

    /// The projection onto the symmetric tensors with the target traces.
    fn affine(&self, t: &[Complex]) -> Vec<Complex> {
        let mut out = self.symmetrise(t);
        let (traces, targets) = (self.traces(&out), self.targets());
        self.shift_traces(
            &mut out,
            [
                targets[0] - traces[0],
                targets[1] - traces[1],
                targets[2] - traces[2],
            ],
        );
        out
    }

    /// `d_ij = Σ_k Γ[i,j,k,k] / (N − 1)`, row-major.
    fn contract(&self, t: &[Complex]) -> Vec<Complex> {
        let Shape { n } = self.shape;
        let factor = self.contraction_factor();
        let mut out = vec![Complex::ZERO; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut total = Complex::ZERO;
                for k in 0..n {
                    total += t[self.shape.at(i, j, k, k)];
                }
                out[i * n + j] = total.scale(factor);
            }
        }
        out
    }

    /// The adjoint of [`Self::contract`], added to `t`.
    fn contract_adjoint(&self, x: &[Complex], t: &mut [Complex]) {
        let Shape { n } = self.shape;
        let factor = self.contraction_factor();
        for i in 0..n {
            for j in 0..n {
                let value = x[i * n + j].scale(factor);
                for k in 0..n {
                    t[self.shape.at(i, j, k, k)] += value;
                }
            }
        }
    }

    /// The linear part of the two-hole map: `Γ + K_Q(d(Γ))`.
    fn q_linear(&self, t: &[Complex]) -> Vec<Complex> {
        let Shape { n } = self.shape;
        let s = self.shape;
        let d = self.contract(t);
        let mut out = t.to_vec();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    // −δ_kl d_ij, +δ_il d_kj, +δ_jk d_il, −δ_ij d_kl.
                    out[s.at(i, j, k, k)] += d[i * n + j].scale(-1.0);
                    out[s.at(i, j, k, i)] += d[k * n + j];
                    out[s.at(i, j, j, k)] += d[i * n + k];
                    out[s.at(i, i, j, k)] += d[j * n + k].scale(-1.0);
                }
            }
        }
        out
    }

    /// The adjoint of [`Self::q_linear`].
    fn q_adjoint(&self, t: &[Complex]) -> Vec<Complex> {
        let Shape { n } = self.shape;
        let s = self.shape;
        let mut x = vec![Complex::ZERO; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut total = Complex::ZERO;
                for c in 0..n {
                    total += t[s.at(a, b, c, c)].scale(-1.0);
                    total += t[s.at(c, b, a, c)];
                    total += t[s.at(a, c, c, b)];
                    total += t[s.at(c, c, a, b)].scale(-1.0);
                }
                x[a * n + b] = total;
            }
        }
        let mut out = t.to_vec();
        self.contract_adjoint(&x, &mut out);
        out
    }

    /// The constant of the two-hole map, `δ_ij δ_kl − δ_il δ_jk`, added.
    fn q_constant(&self, t: &mut [Complex]) {
        let Shape { n } = self.shape;
        for i in 0..n {
            for k in 0..n {
                t[self.shape.at(i, i, k, k)] += Complex::ONE;
                t[self.shape.at(i, k, k, i)] += Complex::real(-1.0);
            }
        }
    }

    /// The particle–hole map, which is linear: `Γ[i,j,k,l] + δ_jk d_il`.
    fn g_linear(&self, t: &[Complex]) -> Vec<Complex> {
        let Shape { n } = self.shape;
        let d = self.contract(t);
        let mut out = t.to_vec();
        for i in 0..n {
            for j in 0..n {
                for l in 0..n {
                    out[self.shape.at(i, j, j, l)] += d[i * n + l];
                }
            }
        }
        out
    }

    /// The adjoint of [`Self::g_linear`].
    fn g_adjoint(&self, t: &[Complex]) -> Vec<Complex> {
        let Shape { n } = self.shape;
        let mut x = vec![Complex::ZERO; n * n];
        for a in 0..n {
            for b in 0..n {
                let mut total = Complex::ZERO;
                for j in 0..n {
                    total += t[self.shape.at(a, j, j, b)];
                }
                x[a * n + b] = total;
            }
        }
        let mut out = t.to_vec();
        self.contract_adjoint(&x, &mut out);
        out
    }

    /// The two-hole matrix of `Γ`.
    fn q_map(&self, t: &[Complex]) -> Vec<Complex> {
        let mut out = self.q_linear(t);
        self.q_constant(&mut out);
        out
    }

    /// The matrix a tensor is positive as: for `D` and `Q`, rows `(i,k)`
    /// and columns `(j,l)`; for `G`, rows `(l,k)` and columns `(i,j)`.
    fn matrix(&self, t: &[Complex], particle_hole: bool) -> Matrix<Complex> {
        let Shape { n } = self.shape;
        let mut out = Matrix::<Complex>::square(n * n);
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        let value = t[self.shape.at(i, j, k, l)];
                        if particle_hole {
                            out.set(l * n + k, i * n + j, value);
                        } else {
                            out.set(i * n + k, j * n + l, value);
                        }
                    }
                }
            }
        }
        out
    }

    /// The nearest tensor whose matrix is positive semidefinite, and the
    /// smallest eigenvalue of the matrix given.
    fn clip(&self, ctx: &Ctx, t: &[Complex], particle_hole: bool) -> Result<(Vec<Complex>, f64)> {
        let Shape { n } = self.shape;
        let size = n * n;
        let raw = self.matrix(t, particle_hole);
        // The Hermitian part: the tensors here are Hermitian to rounding,
        // and the eigensolver asks for it exactly.
        let mut hermitian_part = Matrix::<Complex>::square(size);
        for r in 0..size {
            hermitian_part.set(r, r, Complex::real(raw.get(r, r).re));
            for c in 0..r {
                let mean = (raw.get(r, c) + raw.get(c, r).conj()).scale(0.5);
                hermitian_part.set(r, c, mean);
                hermitian_part.set(c, r, mean.conj());
            }
        }
        let (values, vectors) = hermitian::eigh(ctx, &hermitian_part)?;
        let lowest = values.first().copied().unwrap_or(0.0);
        let mut clipped = Matrix::<Complex>::square(size);
        for (e, &value) in values.iter().enumerate() {
            if value <= 0.0 {
                continue;
            }
            let column = vectors.column(e);
            for (c, right) in column.iter().enumerate() {
                let right = right.conj().scale(value);
                for (r, left) in column.iter().enumerate() {
                    clipped.set(r, c, clipped.get(r, c) + *left * right);
                }
            }
        }
        let mut out = vec![Complex::ZERO; self.shape.len()];
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    for l in 0..n {
                        out[self.shape.at(i, j, k, l)] = if particle_hole {
                            clipped.get(l * n + k, i * n + j)
                        } else {
                            clipped.get(i * n + k, j * n + l)
                        };
                    }
                }
            }
        }
        Ok((out, lowest))
    }

    /// The smallest eigenvalue of each positivity matrix of `Γ`.
    fn positivity(&self, ctx: &Ctx, t: &[Complex]) -> Result<Positivity> {
        Ok(Positivity {
            d: self.clip(ctx, t, false)?.1,
            q: self.clip(ctx, &self.q_map(t), false)?.1,
            g: self.clip(ctx, &self.g_linear(t), true)?.1,
        })
    }

    /// The triple of `Γ`: its own tensor, and its `Q` and `G` when those
    /// conditions are on.
    fn lift(&self, t: &[Complex]) -> Triple {
        Triple {
            d: t.to_vec(),
            q: self.conditions.q.then(|| self.q_map(t)),
            g: self.conditions.g.then(|| self.g_linear(t)),
        }
    }

    /// `(1 + L_Q†L_Q + L_G†L_G) δ` restricted to the allowed directions.
    fn normal(&self, delta: &[Complex]) -> Vec<Complex> {
        let mut out = delta.to_vec();
        if self.conditions.q {
            axpy(&mut out, 1.0, &self.q_adjoint(&self.q_linear(delta)));
        }
        if self.conditions.g {
            axpy(&mut out, 1.0, &self.g_adjoint(&self.g_linear(delta)));
        }
        self.tangent(&out)
    }

    /// The `Γ` of the affine set whose triple is nearest `target`.
    fn nearest(&self, ctx: &Ctx, target: &Triple) -> Result<Vec<Complex>> {
        let start = self.affine(&target.d);
        let lifted = self.lift(&start);
        let mut gradient = difference(&target.d, &lifted.d);
        if let (Some(q), Some(q0)) = (&target.q, &lifted.q) {
            axpy(&mut gradient, 1.0, &self.q_adjoint(&difference(q, q0)));
        }
        if let (Some(g), Some(g0)) = (&target.g, &lifted.g) {
            axpy(&mut gradient, 1.0, &self.g_adjoint(&difference(g, g0)));
        }
        // Projected twice: where the gradient is orthogonal to the allowed
        // directions the first projection is what its rounding left, which
        // has no symmetry of its own; the second makes it a direction.
        let rhs = self.tangent(&self.tangent(&gradient));
        let scale = real_dot(&rhs, &rhs);
        let floor = CG_ROUNDING * CG_ROUNDING * real_dot(&target.d, &target.d);
        let mut delta = vec![Complex::ZERO; rhs.len()];
        if scale > floor {
            let mut residual = rhs.clone();
            let mut direction = rhs;
            let mut rr = scale;
            for step in 0..CG_MAX_STEPS {
                if step % 16 == 0 {
                    ctx.check_cancelled()?;
                }
                let applied = self.normal(&direction);
                let curvature = real_dot(&direction, &applied);
                // The operator is the identity plus positive terms on the
                // allowed directions: a curvature below the direction's own
                // square is rounding, and the step is not taken.
                if curvature.is_nan() || curvature < 0.5 * real_dot(&direction, &direction) {
                    break;
                }
                let alpha = rr / curvature;
                axpy(&mut delta, alpha, &direction);
                axpy(&mut residual, -alpha, &applied);
                let next = real_dot(&residual, &residual);
                if next <= CG_TOLERANCE * CG_TOLERANCE * scale {
                    break;
                }
                let beta = next / rr;
                rr = next;
                for (d, r) in direction.iter_mut().zip(&residual) {
                    *d = *r + d.scale(beta);
                }
            }
        }
        let mut out = start;
        axpy(&mut out, 1.0, &delta);
        Ok(out)
    }
}

/// A point of the lifted space.
struct Triple {
    d: Vec<Complex>,
    q: Option<Vec<Complex>>,
    g: Option<Vec<Complex>>,
}

impl Triple {
    /// `x·self + y·other`, part by part.
    fn combine(&self, x: f64, other: &Self, y: f64) -> Self {
        let part = |a: &[Complex], b: &[Complex]| -> Vec<Complex> {
            a.iter()
                .zip(b)
                .map(|(p, q)| p.scale(x) + q.scale(y))
                .collect()
        };
        let both = |a: &Option<Vec<Complex>>, b: &Option<Vec<Complex>>| match (a, b) {
            (Some(a), Some(b)) => Some(part(a, b)),
            _ => None,
        };
        Self {
            d: part(&self.d, &other.d),
            q: both(&self.q, &other.q),
            g: both(&self.g, &other.g),
        }
    }

    fn distance_squared(&self, other: &Self) -> f64 {
        let part = |a: &[Complex], b: &[Complex]| {
            a.iter()
                .zip(b)
                .fold(0.0, |acc, (x, y)| acc + (*x - *y).norm_sqr())
        };
        let mut total = part(&self.d, &other.d);
        if let (Some(a), Some(b)) = (&self.q, &other.q) {
            total += part(a, b);
        }
        if let (Some(a), Some(b)) = (&self.g, &other.g) {
            total += part(a, b);
        }
        total
    }
}

fn tensor(two: &TwoRdm) -> Vec<Complex> {
    two.re
        .iter()
        .zip(&two.im)
        .map(|(&re, &im)| Complex::new(re, im))
        .collect()
}

fn frame(two: &TwoRdm, options: &Options) -> Result<Frame> {
    let n = two.spin_orbitals;
    if n == 0 || !n.is_multiple_of(2) || two.re.len() != n.pow(4) || two.im.len() != n.pow(4) {
        return Err(invalid(
            "two",
            format!(
                "a two-particle matrix on {n} spin orbitals with {} and {} entries is malformed",
                two.re.len(),
                two.im.len()
            ),
        ));
    }
    if n > MAX_SPIN_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("purifying a two-particle matrix on {n} spin orbitals"),
            hint: Some(format!(
                "this module stops at {MAX_SPIN_ORBITALS} spin orbitals, as the estimators do"
            )),
        });
    }
    if two.re.iter().chain(&two.im).any(|v| !v.is_finite()) {
        return Err(invalid("two", "an element is not finite".into()));
    }
    let Sector { alpha, beta } = options.sector;
    if alpha > n / 2 || beta > n / 2 {
        return Err(invalid(
            "sector",
            format!(
                "({alpha}, {beta}) electrons do not fit {} spatial orbitals",
                n / 2
            ),
        ));
    }
    if alpha + beta < 2 {
        return Err(QError::Unsupported {
            what: format!(
                "purifying the two-particle matrix of {} electrons",
                alpha + beta
            ),
            hint: Some(
                "the contraction to the one-particle matrix divides by N - 1; below two \
                 electrons the two-particle matrix is zero"
                    .into(),
            ),
        });
    }
    if options.max_iterations == 0 {
        return Err(invalid(
            "max_iterations",
            "at least one alternation is needed".into(),
        ));
    }
    if !(options.tolerance.is_finite() && options.tolerance > 0.0) {
        return Err(invalid(
            "tolerance",
            format!("{} is not a positive number", options.tolerance),
        ));
    }
    Ok(Frame {
        shape: Shape { n },
        sector: options.sector,
        spin_blocks: options.spin_blocks,
        conditions: options.conditions,
    })
}

/// Bytes [`run`] holds: nine tensors of the lifted iteration, the
/// conjugate-gradient vectors and three `n² × n²` complex matrices of an
/// eigendecomposition.
fn workspace_bytes(n: usize) -> u64 {
    20 * 16 * (n as u64).pow(4)
}

fn pack(shape: Shape, t: &[Complex]) -> TwoRdm {
    TwoRdm {
        spin_orbitals: shape.n,
        re: t.iter().map(|z| z.re).collect(),
        im: t.iter().map(|z| z.im).collect(),
    }
}

/// The smallest eigenvalues of the `D`, `Q` and `G` matrices of `two` for
/// `electrons` electrons, as given: nothing is symmetrised first beyond
/// taking the Hermitian part of each matrix.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed matrix;
/// [`QError::Unsupported`] below two electrons or above
/// [`MAX_SPIN_ORBITALS`]; the refusals of the Hermitian eigensolver.
pub fn positivity(ctx: &Ctx, two: &TwoRdm, electrons: usize) -> Result<Positivity> {
    let options = Options::new(Sector {
        alpha: electrons.min(two.spin_orbitals / 2),
        beta: electrons.saturating_sub(two.spin_orbitals / 2),
    });
    let frame = frame(two, &options)?;
    let _memory = Reservation::new(ctx, workspace_bytes(two.spin_orbitals))?;
    frame.positivity(ctx, &tensor(two))
}

/// The two-hole matrix `Q[i,j,k,l] = ⟨a_j a_l a†_k a†_i⟩` and the
/// particle–hole matrix `G[i,j,k,l] = ⟨a†_i a_j a†_k a_l⟩` that follow
/// from `two` for `electrons` electrons, in the layout of [`TwoRdm`].
///
/// # Errors
/// As [`positivity`].
pub fn derived(two: &TwoRdm, electrons: usize) -> Result<(TwoRdm, TwoRdm)> {
    let options = Options::new(Sector {
        alpha: electrons.min(two.spin_orbitals / 2),
        beta: electrons.saturating_sub(two.spin_orbitals / 2),
    });
    let frame = frame(two, &options)?;
    let t = tensor(two);
    Ok((
        pack(frame.shape, &frame.q_map(&t)),
        pack(frame.shape, &frame.g_linear(&t)),
    ))
}

/// Project the measured two-particle matrix `two` onto the matrices of
/// `options.sector` that are Hermitian, antisymmetric, of the right traces
/// and — as far as [`Options::conditions`] asks — positive in `D`, `Q` and
/// `G`, and contract the one-particle matrix from the result.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed or nonfinite matrix, a sector
/// that does not fit the orbitals, or limits outside their ranges;
/// [`QError::Unsupported`] below two electrons or above
/// [`MAX_SPIN_ORBITALS`]; [`QError::MemoryExceeded`]; the refusals of the
/// Hermitian eigensolver; cancellation. Reaching
/// [`Options::max_iterations`] is not an error: [`Output::converged`] is
/// false and the residual and the eigenvalues say how far it got.
pub fn run(ctx: &Ctx, two: &TwoRdm, options: &Options) -> Result<Output> {
    ctx.check_cancelled()?;
    let frame = frame(two, options)?;
    let n = two.spin_orbitals;
    let _memory = Reservation::new(ctx, workspace_bytes(n))?;
    let given = tensor(two);
    let start = frame.affine(&given);
    let before = frame.positivity(ctx, &start)?;

    // The alternating direction method of multipliers on
    // min ½‖X − X₀‖² over X in the affine set and Z in the cone, X = Z.
    let anchor = frame.lift(&start);
    let mut point = anchor.combine(1.0, &anchor, 0.0);
    let mut gamma = start;
    let mut dual = anchor.combine(0.0, &anchor, 0.0);
    let rho = PENALTY;
    let mut iterations = 0;
    let mut residual = f64::INFINITY;
    let mut converged = false;
    while iterations < options.max_iterations {
        ctx.check_cancelled()?;
        iterations += 1;
        // Z: the cone's nearest point to X + U.
        let shifted = point.combine(1.0, &dual, 1.0);
        let positive = Triple {
            d: frame.clip(ctx, &shifted.d, false)?.0,
            q: match &shifted.q {
                Some(q) => Some(frame.clip(ctx, q, false)?.0),
                None => None,
            },
            g: match &shifted.g {
                Some(g) => Some(frame.clip(ctx, g, true)?.0),
                None => None,
            },
        };
        // U: what the cone removed.
        dual = shifted.combine(1.0, &positive, -1.0);
        // X: the affine set's nearest point to (X₀ + ρ(Z − U))/(1 + ρ).
        let target = anchor.combine(
            1.0 / (1.0 + rho),
            &positive.combine(1.0, &dual, -1.0),
            rho / (1.0 + rho),
        );
        gamma = frame.nearest(ctx, &target)?;
        point = frame.lift(&gamma);
        residual = point.distance_squared(&positive).sqrt();
        if residual <= options.tolerance {
            converged = true;
            break;
        }
    }

    let after = frame.positivity(ctx, &gamma)?;
    let change = gamma
        .iter()
        .zip(&given)
        .fold(0.0, |acc, (x, y)| acc + (*x - *y).norm_sqr())
        .sqrt();
    let d = frame.contract(&gamma);
    let mut one = OneRdm::zeros(n);
    for i in 0..n {
        for j in 0..n {
            // D[i,j] = ⟨a†_j a_i⟩ = d_ji.
            one.re[i * n + j] = d[j * n + i].re;
            one.im[i * n + j] = d[j * n + i].im;
        }
    }
    Ok(Output {
        one,
        two: pack(frame.shape, &gamma),
        iterations,
        converged,
        residual,
        change,
        before,
        after,
    })
}

/// How a one-particle matrix is projected on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OneBodyRule {
    /// Onto `0 ≤ D ≤ 1` with `tr D_σ = N_σ`: the nearest matrix an ensemble
    /// of states of the sector can have.
    #[default]
    Ensemble,
    /// To a projector of rank `N_σ` in each spin block by McWeeny's
    /// iteration: the matrix of a single determinant.
    Idempotent,
}

/// The eigenvalues `λ − τ` clamped to `[0, 1]` with `τ` chosen so that
/// they sum to `count`: the projection onto the capped simplex.
fn capped_simplex(values: &[f64], count: f64) -> Vec<f64> {
    let total = |shift: f64| {
        values
            .iter()
            .fold(0.0, |acc, v| acc + (v - shift).clamp(0.0, 1.0))
    };
    let (mut low, mut high) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |acc, v| {
            (acc.0.min(v - 1.0), acc.1.max(*v))
        });
    // `total` falls from the number of values at `low` to zero at `high`.
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if total(middle) > count {
            low = middle;
        } else {
            high = middle;
        }
    }
    let shift = 0.5 * (low + high);
    values.iter().map(|v| (v - shift).clamp(0.0, 1.0)).collect()
}

/// Project a measured one-particle matrix onto the matrices of `sector`:
/// Hermitian, block-diagonal in spin, and by `rule` either an ensemble's
/// (`0 ≤ D ≤ 1`, traces `N_α`, `N_β`) or a determinant's (idempotent).
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed or nonfinite matrix, a sector
/// that does not fit, or — under [`OneBodyRule::Idempotent`] — a matrix
/// whose McWeeny iteration does not reach a projector of rank `N_σ` within
/// [`IDEMPOTENCY_TOLERANCE`]: it is then not near a single determinant of
/// the sector, and the ensemble rule is the one that applies;
/// [`QError::Unsupported`] above [`MAX_SPIN_ORBITALS`]; the refusals of
/// the Hermitian eigensolver.
pub fn one_body(ctx: &Ctx, one: &OneRdm, sector: Sector, rule: OneBodyRule) -> Result<OneRdm> {
    let n = one.spin_orbitals;
    if n == 0 || !n.is_multiple_of(2) || one.re.len() != n * n || one.im.len() != n * n {
        return Err(invalid(
            "one",
            format!("a one-particle matrix on {n} spin orbitals is malformed"),
        ));
    }
    if n > MAX_SPIN_ORBITALS {
        return Err(QError::Unsupported {
            what: format!("purifying a one-particle matrix on {n} spin orbitals"),
            hint: Some(format!(
                "this module stops at {MAX_SPIN_ORBITALS} spin orbitals"
            )),
        });
    }
    if one.re.iter().chain(&one.im).any(|v| !v.is_finite()) {
        return Err(invalid("one", "an element is not finite".into()));
    }
    let m = n / 2;
    if sector.alpha > m || sector.beta > m {
        return Err(invalid(
            "sector",
            format!(
                "({}, {}) electrons do not fit {m} spatial orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    let mut out = OneRdm::zeros(n);
    for (spin, electrons) in [(0, sector.alpha), (1, sector.beta)] {
        ctx.check_cancelled()?;
        let mut block = Matrix::<Complex>::square(m);
        for p in 0..m {
            for q in 0..m {
                let (a, b) = (
                    one.get(2 * p + spin, 2 * q + spin),
                    one.get(2 * q + spin, 2 * p + spin).conj(),
                );
                block.set(p, q, (a + b).scale(0.5));
            }
            let diagonal = block.get(p, p).re;
            block.set(p, p, Complex::real(diagonal));
        }
        let purified = match rule {
            OneBodyRule::Ensemble => {
                let (values, vectors) = hermitian::eigh(ctx, &block)?;
                let clipped = capped_simplex(&values, electrons as f64);
                let mut rebuilt = Matrix::<Complex>::square(m);
                for (e, &value) in clipped.iter().enumerate() {
                    let column = vectors.column(e);
                    for (q, right) in column.iter().enumerate() {
                        let right = right.conj().scale(value);
                        for (p, left) in column.iter().enumerate() {
                            rebuilt.set(p, q, rebuilt.get(p, q) + *left * right);
                        }
                    }
                }
                rebuilt
            }
            OneBodyRule::Idempotent => mcweeny(ctx, &block, electrons)?,
        };
        for p in 0..m {
            for q in 0..m {
                let value = purified.get(p, q);
                out.re[(2 * p + spin) * n + 2 * q + spin] = value.re;
                out.im[(2 * p + spin) * n + 2 * q + spin] = value.im;
            }
        }
    }
    Ok(out)
}

/// `D ← 3D² − 2D³` to a projector of rank `electrons`.
fn mcweeny(ctx: &Ctx, start: &Matrix<Complex>, electrons: usize) -> Result<Matrix<Complex>> {
    let m = start.rows();
    let refuse = |defect: f64, trace: f64| {
        invalid(
            "one",
            format!(
                "McWeeny's iteration ended {defect:e} from a projector with trace {trace} for \
                 {electrons} electrons: the matrix is not near a single determinant of the \
                 sector"
            ),
        )
    };
    let mut d = start.clone();
    let (mut defect, mut trace) = (f64::INFINITY, 0.0);
    for _ in 0..MCWEENY_MAX_STEPS {
        let d2 = hermitian::matmul(ctx, &d, &d)?;
        let d3 = hermitian::matmul(ctx, &d2, &d)?;
        defect = 0.0;
        trace = 0.0;
        for p in 0..m {
            trace += d.get(p, p).re;
            for q in 0..m {
                defect = f64::max(defect, (d2.get(p, q) - d.get(p, q)).abs());
            }
        }
        if !(defect.is_finite() && trace.is_finite()) {
            return Err(refuse(defect, trace));
        }
        if defect <= IDEMPOTENCY_TOLERANCE {
            break;
        }
        let mut next = Matrix::<Complex>::square(m);
        for p in 0..m {
            for q in 0..m {
                next.set(p, q, d2.get(p, q).scale(3.0) + d3.get(p, q).scale(-2.0));
            }
        }
        d = next;
    }
    if defect > IDEMPOTENCY_TOLERANCE || (trace - electrons as f64).abs() > 1e-6 {
        return Err(refuse(defect, trace));
    }
    Ok(d)
}

/// The α qubits: the even bits.
const ALPHA: u64 = 0x5555_5555_5555_5555;

/// A table of measured determinants after postselection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Postselected {
    /// The outcomes of the sector with their counts, in the order given.
    pub kept: Vec<(u64, u64)>,
    /// Shots kept.
    pub kept_shots: u64,
    /// Shots discarded.
    pub discarded_shots: u64,
}

/// Check a table of counted determinants on `orbitals` spatial orbitals:
/// every outcome inside the register and none listed twice.
///
/// # Errors
/// [`QError::InvalidInput`] naming the outcome; above 32 orbitals.
pub fn check_counts(counts: &[(u64, u64)], orbitals: usize) -> Result<()> {
    if orbitals == 0 || orbitals > 32 {
        return Err(invalid(
            "counts",
            format!("{orbitals} spatial orbitals do not fit a 64-bit outcome"),
        ));
    }
    let mut seen: Vec<u64> = counts.iter().map(|&(word, _)| word).collect();
    seen.sort_unstable();
    if let Some(&[word, _]) = seen.array_windows::<2>().find(|[a, b]| a == b) {
        return Err(invalid(
            "counts",
            format!("outcome {word:#b} is listed twice"),
        ));
    }
    if orbitals < 32
        && let Some(&word) = seen.last()
        && word >> (2 * orbitals) != 0
    {
        return Err(invalid(
            "counts",
            format!(
                "outcome {word:#b} is outside a register of {} qubits",
                2 * orbitals
            ),
        ));
    }
    Ok(())
}

/// Keep the outcomes of `counts` that are determinants of `sector`:
/// `N_α` of the even bits set and `N_β` of the odd ones, bit `2p` the α
/// spin of orbital `p` and bit `2p + 1` its β spin.
///
/// # Errors
/// As [`check_counts`], and [`QError::InvalidInput`] for a sector that
/// does not fit the orbitals.
pub fn postselect(counts: &[(u64, u64)], orbitals: usize, sector: Sector) -> Result<Postselected> {
    check_counts(counts, orbitals)?;
    if sector.alpha > orbitals || sector.beta > orbitals {
        return Err(invalid(
            "sector",
            format!(
                "({}, {}) electrons do not fit {orbitals} spatial orbitals",
                sector.alpha, sector.beta
            ),
        ));
    }
    let mut out = Postselected {
        kept: Vec::new(),
        kept_shots: 0,
        discarded_shots: 0,
    };
    for &(word, count) in counts {
        let alpha = (word & ALPHA).count_ones() as usize;
        let beta = (word & !ALPHA).count_ones() as usize;
        if alpha == sector.alpha && beta == sector.beta {
            out.kept.push((word, count));
            out.kept_shots = out.kept_shots.saturating_add(count);
        } else {
            out.discarded_shots = out.discarded_shots.saturating_add(count);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_sim::rng::SplitMix64;

    fn frame_of(n: usize, alpha: usize, beta: usize) -> Frame {
        Frame {
            shape: Shape { n },
            sector: Sector { alpha, beta },
            spin_blocks: true,
            conditions: Conditions::default(),
        }
    }

    fn random(rng: &mut SplitMix64, len: usize) -> Vec<Complex> {
        (0..len)
            .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect()
    }

    fn complex_dot(a: &[Complex], b: &[Complex]) -> Complex {
        a.iter()
            .zip(b)
            .fold(Complex::ZERO, |acc, (x, y)| acc + x.conj() * *y)
    }

    #[test]
    fn the_adjoints_are_adjoint() {
        let frame = frame_of(4, 2, 1);
        let mut rng = SplitMix64::new(11);
        let len = frame.shape.len();
        for _ in 0..4 {
            let (x, y) = (random(&mut rng, len), random(&mut rng, len));
            let q = complex_dot(&frame.q_linear(&x), &y) - complex_dot(&x, &frame.q_adjoint(&y));
            let g = complex_dot(&frame.g_linear(&x), &y) - complex_dot(&x, &frame.g_adjoint(&y));
            assert!(q.abs() < 1e-12 && g.abs() < 1e-12, "{q:?} {g:?}");
        }
    }

    #[test]
    fn the_symmetry_projections_are_projections_with_the_stated_traces() {
        let frame = frame_of(4, 2, 1);
        let mut rng = SplitMix64::new(3);
        let x = random(&mut rng, frame.shape.len());
        let once = frame.symmetrise(&x);
        let twice = frame.symmetrise(&once);
        assert!(difference(&once, &twice).iter().all(|z| z.abs() < 1e-14));
        // Orthogonal: ⟨x − Px, Px⟩ = 0.
        assert!(real_dot(&difference(&x, &once), &once).abs() < 1e-12);
        let fixed = frame.affine(&x);
        let traces = frame.traces(&fixed);
        for (trace, target) in traces.iter().zip(frame.targets()) {
            assert!((trace - target).abs() < 1e-12, "{traces:?}");
        }
        assert!(
            difference(&fixed, &frame.symmetrise(&fixed))
                .iter()
                .all(|z| z.abs() < 1e-13)
        );
        let flat = frame.tangent(&x);
        assert!(frame.traces(&flat).iter().all(|t| t.abs() < 1e-12));
        assert!(real_dot(&difference(&x, &flat), &flat).abs() < 1e-12);
    }

    #[test]
    fn the_capped_simplex_keeps_the_trace_and_the_bounds() {
        let out = capped_simplex(&[1.2, 0.9, 0.3, -0.1], 2.0);
        assert!((out.iter().sum::<f64>() - 2.0).abs() < 1e-12);
        assert!(out.iter().all(|v| (0.0..=1.0).contains(v)));
        // Already feasible: unchanged.
        let same = capped_simplex(&[1.0, 0.75, 0.25, 0.0], 2.0);
        for (a, b) in same.iter().zip([1.0, 0.75, 0.25, 0.0]) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn postselection_counts_spins_on_alternate_bits() {
        let sector = Sector { alpha: 1, beta: 1 };
        // 0b0011: orbital 0 doubly occupied. 0b0101: two α. 0b0110: β of
        // orbital 0 and α of orbital 1.
        let counts = vec![(0b0011, 5), (0b0101, 2), (0b0110, 3), (0b0001, 1)];
        let out = postselect(&counts, 2, sector).unwrap();
        assert_eq!(out.kept, vec![(0b0011, 5), (0b0110, 3)]);
        assert_eq!((out.kept_shots, out.discarded_shots), (8, 3));
        assert!(postselect(&[(0b1_0000, 1)], 2, sector).is_err());
        assert!(postselect(&[(1, 1), (1, 2)], 2, sector).is_err());
        assert!(postselect(&counts, 2, Sector { alpha: 3, beta: 0 }).is_err());
    }
}
