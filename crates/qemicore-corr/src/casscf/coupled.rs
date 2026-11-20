//! The orbital–configuration coupling of the orbital Hessian: what the
//! second-order optimiser ([`super::Optimizer::SecondOrder`]) adds to the
//! fixed-density Hessian so that the model is the second derivative of the
//! energy the iteration actually minimises.
//!
//! # What is computed
//!
//! Let `H(x)` be the active Hamiltonian in the orbitals rotated by `x`,
//! `|I⟩` the states at `x = 0` with eigenvalues `E_I`, and `w_I` their
//! weights (one state with weight one for a state-specific calculation).
//! The energy `E(x) = Σ_I w_I E_I(x)`, each `E_I` the eigenvalue re-solved at
//! `x`, has by second-order perturbation theory
//!
//! ```text
//! ∂²E/∂x∂x′ = Σ_I w_I [ ⟨I|H^{xx′}|I⟩ + 2 ⟨I|H^x|I′(x′)⟩ ],
//! |I′(x′)⟩ = − Σ_{K≠I} |K⟩ ⟨K|H^{x′}|I⟩ / (E_K − E_I).
//! ```
//!
//! The first term is the fixed-density Hessian the default iteration uses
//! (`orbital.rs`). The second is the coupling, applied here to a vector `x′`
//! without being formed:
//!
//! 1. the first-order change `H′ = Σ x′ ∂H/∂x` of the active Hamiltonian —
//!    the integrals among occupied orbitals with one index rotated at a time
//!    ([`occupied_derivative`]), folded over the core exactly as the active
//!    Hamiltonian itself is;
//! 2. for every state, the response `|I′⟩`: outside the averaged states the
//!    solution of `(H − E_I)|I′⟩ = −Q H′|I⟩`, `Q` projecting the averaged
//!    states out, by preconditioned conjugate gradients on products of the
//!    Hamiltonian with vectors ([`casci::direct::hamiltonian_product`],
//!    which serves both configuration solvers); between two averaged states
//!    of *different* weight the explicit term `−|J⟩⟨J|H′|I⟩/(E_J − E_I)`,
//!    which between states of equal weight cancels in the sum over `I` and
//!    is left out;
//! 3. the symmetrised transition densities of `|I⟩` and `|I′⟩`, by
//!    polarisation of the state densities,
//!    `½[D(I + I′) − D(I − I′)]`, weighted and summed;
//! 4. the orbital gradient formula evaluated with those densities in place of
//!    the state's, the closed core's own part left out
//!    ([`Occupied::response`]): the gradient is linear in the densities, and
//!    `⟨I|∂H/∂x|I′⟩ + ⟨I′|∂H/∂x|I⟩` is that linear map on the transition
//!    density.
//!
//! The result is negative semidefinite as a matrix for one state and for an
//! average with non-increasing weights: the relaxed energy curves below the
//! fixed-density one (`relaxed.rs`). The tests compare the lowest eigenvalue
//! of the Hessian these products give with that of the relaxed Hessian by
//! central differences of the exact gradient over every rotation, for one
//! state, an equal-weight average and an unequal one, and check that the
//! iteration built on them converges at second order.
//!
//! # The linear solve
//!
//! With every lower state of the same spin in the average — which is how
//! the states are chosen ([`casci::lowest_of_spin`]) — `H − E_I` is positive
//! on the part of the complement the right-hand side lives in. It is *not*
//! positive on states of another spin lying below `|I⟩` (the `M_S = 0`
//! triplet under an excited singlet). The right-hand side has no component
//! on them and the Hamiltonian commutes with `S²`, so in exact arithmetic
//! the iteration never meets them; in floating point a component of
//! rounding size along a negative mode is amplified by every
//! conjugate-gradient step (measured: to `1e-10` of the right-hand side in
//! twenty iterations, where the solve then broke down). For states chosen
//! by spin the operator solved with is therefore
//! `H − E_I + SPIN_PENALTY·(S² − s(s+1))²`, `s` the spin the sector is
//! high-spin for: the added term is zero on the spin of the states, so the
//! response is the same vector, and at least `4·SPIN_PENALTY` on any other
//! spin, which lifts those states above the ones solved for. `S²` is
//! applied determinant by determinant ([`spin_squared_product`]). For one
//! state — the lowest of its sector whatever its spin — nothing lies below
//! and nothing is added. The preconditioner is the determinant diagonal
//! averaged over the determinants of one spatial occupation, which `S²`
//! only permutes, so it commutes with `S²` too.
//!
//! A direction of non-positive curvature, or no convergence in
//! [`MAX_ITERATIONS`], is a [`QError::Numeric`]: the response is then
//! singular (a degenerate level outside the optimised states) and no step
//! is taken on a product that was not solved.
//!
//! # Determinism
//!
//! The products and the densities are the configuration solver's
//! thread-count-independent ones; every loop here is serial in index order.

use std::cell::Cell;
use std::collections::HashMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::orbital::{self, Layout};
use super::rdm::{Occupied, two_particle_density_with};
use super::{Evaluated, numeric};
use crate::active::ActiveHamiltonian;
use crate::casci::{self, Sector};

/// Residual of a response equation at which it is accepted, relative to its
/// right-hand side.
pub(super) const RESIDUAL_TOLERANCE: f64 = 1e-11;

/// Conjugate-gradient iterations allowed for one response equation.
pub(super) const MAX_ITERATIONS: u32 = 400;

/// Weight, in Hartree, of `(S² − s(s+1))²` in the operator a response of
/// spin-selected states is solved with.
pub(super) const SPIN_PENALTY: f64 = 1.0;

/// Smallest value the preconditioner divides by, in Hartree.
const PRECONDITIONER_FLOOR: f64 = 5e-2;

/// Largest residual `‖H c − E c‖` of a state handed to the coupling: above
/// it the vector is not an eigenvector of the Hamiltonian the products
/// apply, and the response would be of something else.
const EIGEN_RESIDUAL: f64 = 1e-6;

/// A right-hand side shorter than this fraction of the vector it is the
/// projection of is rounding.
const NEGLIGIBLE: f64 = 1e-13;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for (x, y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    for (out, value) in y.iter_mut().zip(x) {
        *out += alpha * value;
    }
}

/// The first-order change of the integrals among the `o` occupied orbitals
/// (the first `o` of `layout`) under `C → C·(1 + K)`: the one-electron block
/// `o × o` and the two-electron block, flat `o⁴`.
///
/// `g1(t, q, r, s)` is `(tq|rs)` for any orbital `t` and occupied `q`, `r`
/// and `s` — the only integrals a singly rotated occupied block contains.
pub(super) fn occupied_derivative(
    h: &Matrix<f64>,
    layout: Layout,
    generator: &Matrix<f64>,
    g1: impl Fn(usize, usize, usize, usize) -> f64,
) -> (Matrix<f64>, Vec<f64>) {
    let (n, o) = (layout.orbitals, layout.occupied());
    let mut one = Matrix::zeros(o, o);
    for p in 0..o {
        for q in 0..o {
            let mut acc = 0.0;
            for t in 0..n {
                acc += generator.get(t, p) * h.get(t, q) + generator.get(t, q) * h.get(p, t);
            }
            one.set(p, q, acc);
        }
    }
    // A[p,q,r,s] = Σ_t K[t,p] (tq|rs): the first index rotated.
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * o + q) * o + r) * o + s;
    let mut first = vec![0.0; o * o * o * o];
    for p in 0..o {
        for t in 0..n {
            let k = generator.get(t, p);
            if k == 0.0 {
                continue;
            }
            for q in 0..o {
                for r in 0..o {
                    for s in 0..o {
                        first[at(p, q, r, s)] += k * g1(t, q, r, s);
                    }
                }
            }
        }
    }
    let mut two = vec![0.0; o * o * o * o];
    for p in 0..o {
        for q in 0..o {
            for r in 0..o {
                for s in 0..o {
                    two[at(p, q, r, s)] = first[at(p, q, r, s)]
                        + first[at(q, p, r, s)]
                        + first[at(r, s, p, q)]
                        + first[at(s, r, p, q)];
                }
            }
        }
    }
    (one, two)
}

/// The mean of the eight permutation images of every element of a flat
/// `m⁴` array: what the derivative is analytically, made exact.
fn symmetrised(two: &[f64], m: usize) -> Vec<f64> {
    let at = |p: usize, q: usize, r: usize, s: usize| two[((p * m + q) * m + r) * m + s];
    let mut out = vec![0.0; two.len()];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    out[((p * m + q) * m + r) * m + s] = 0.125
                        * (((at(p, q, r, s) + at(q, p, r, s)) + (at(p, q, s, r) + at(q, p, s, r)))
                            + ((at(r, s, p, q) + at(s, r, p, q))
                                + (at(r, s, q, p) + at(s, r, q, p))));
                }
            }
        }
    }
    out
}

/// `S²·vector` over the complete ascending `determinants` of a sector with
/// `alpha` and `beta` electrons: `S_z(S_z + 1) + S₋S₊`, the second term one
/// spin flip up and one down through [`casci::ladder`], whose signs are
/// those of the determinants' own ordering.
///
/// # Errors
/// [`QError::Numeric`] if a flip leaves the list, which a complete sector
/// does not allow.
fn spin_squared_product(
    orbitals: usize,
    sector: Sector,
    determinants: &[u64],
    vector: &[f64],
) -> Result<Vec<f64>> {
    let projection = 0.5 * (sector.alpha as f64 - sector.beta as f64);
    let mut out: Vec<f64> = vector
        .iter()
        .map(|value| projection * (projection + 1.0) * value)
        .collect();
    for (&determinant, &value) in determinants.iter().zip(vector) {
        if value == 0.0 {
            continue;
        }
        for q in 0..orbitals {
            // S₊ on orbital q: β out, α in.
            let Some((lowered, first)) = casci::ladder(determinant, 2 * q + 1, false) else {
                continue;
            };
            let Some((raised, second)) = casci::ladder(lowered, 2 * q, true) else {
                continue;
            };
            for p in 0..orbitals {
                // S₋ on orbital p: α out, β in.
                let Some((emptied, third)) = casci::ladder(raised, 2 * p, false) else {
                    continue;
                };
                let Some((target, fourth)) = casci::ladder(emptied, 2 * p + 1, true) else {
                    continue;
                };
                let index = determinants.binary_search(&target).map_err(|_| {
                    numeric("a spin flip left the determinants of the sector".into())
                })?;
                out[index] += first * second * third * fourth * value;
            }
        }
    }
    Ok(out)
}

/// The diagonal of the active Hamiltonian over `determinants`, each
/// element replaced by the mean over the determinants of its spatial
/// occupation.
fn averaged_diagonal(h: &ActiveHamiltonian, determinants: &[u64]) -> Vec<f64> {
    let m = h.one_body.rows();
    let g = |p: usize, q: usize, r: usize, s: usize| h.two_body[((p * m + q) * m + r) * m + s];
    let mut diagonal = Vec::with_capacity(determinants.len());
    let mut keys = Vec::with_capacity(determinants.len());
    let mut sums: HashMap<(u64, u64), (f64, f64)> = HashMap::new();
    for &determinant in determinants {
        let alpha = |t: usize| (determinant >> (2 * t)) & 1;
        let beta = |t: usize| (determinant >> (2 * t + 1)) & 1;
        let mut energy = 0.0;
        let (mut doubly, mut singly) = (0_u64, 0_u64);
        for t in 0..m {
            let (a, b) = (alpha(t), beta(t));
            match a + b {
                2 => doubly |= 1 << t,
                1 => singly |= 1 << t,
                _ => {}
            }
            let occupation = (a + b) as f64;
            if occupation == 0.0 {
                continue;
            }
            energy += occupation * h.one_body.get(t, t);
            for u in 0..m {
                let other = (alpha(u) + beta(u)) as f64;
                let parallel = (a * alpha(u) + b * beta(u)) as f64;
                energy += 0.5 * (occupation * other * g(t, t, u, u) - parallel * g(t, u, u, t));
            }
        }
        diagonal.push(energy);
        keys.push((doubly, singly));
        let entry = sums.entry((doubly, singly)).or_insert((0.0, 0.0));
        entry.0 += energy;
        entry.1 += 1.0;
    }
    for (value, key) in diagonal.iter_mut().zip(&keys) {
        let (sum, count) = sums[key];
        *value = sum / count;
    }
    diagonal
}

/// What the coupling holds of one point: the eigenvalue of each state as
/// the Hamiltonian products see it, and the preconditioner.
pub(super) struct Coupling {
    sector: Sector,
    ci: casci::Solver,
    /// `⟨I|H|I⟩` by one product each.
    energies: Vec<f64>,
    /// The spin-symmetric diagonal; empty when the states span the sector
    /// and there is no response.
    diagonal: Vec<f64>,
    /// Products of an active Hamiltonian with a vector made so far.
    products: Cell<u32>,
    /// `s(s+1)` of the states when they were chosen by spin and the
    /// response is solved with the spin penalty; `None` for the lowest
    /// state of the sector.
    spin: Option<f64>,
}

impl Coupling {
    /// Prepare the coupling at `point`.
    ///
    /// # Errors
    /// The products' own errors; [`QError::Numeric`] when a state is not an
    /// eigenvector of the Hamiltonian the products apply.
    pub(super) fn new<P: Evaluated>(
        ctx: &Ctx,
        point: &P,
        sector: Sector,
        ci: casci::Solver,
    ) -> Result<Self> {
        let states = point.states();
        let this = Self {
            sector,
            ci,
            energies: Vec::new(),
            diagonal: Vec::new(),
            products: Cell::new(0),
            spin: point.spin_selected().then(|| {
                let s = 0.5 * (sector.alpha as f64 - sector.beta as f64).abs();
                s * (s + 1.0)
            }),
        };
        let dimension = states[0].1.coefficients.len();
        if dimension <= states.len() {
            return Ok(this);
        }
        let mut energies = Vec::with_capacity(states.len());
        for (_, state) in &states {
            let image = this.apply(ctx, point.active(), &state.coefficients)?;
            let energy = dot(&state.coefficients, &image);
            let mut residual = image;
            axpy(-energy, &state.coefficients, &mut residual);
            let size = dot(&residual, &residual).sqrt();
            if size.is_nan() || size > EIGEN_RESIDUAL {
                return Err(numeric(format!(
                    "the coupled orbital-configuration step was handed a state that is not an \
                     eigenvector of the active Hamiltonian: residual {size:e}"
                )));
            }
            energies.push(energy);
        }
        let diagonal = averaged_diagonal(point.active(), &states[0].1.determinants);
        Ok(Self {
            energies,
            diagonal,
            ..this
        })
    }

    /// Products of an active Hamiltonian with a vector made so far.
    pub(super) fn products(&self) -> u32 {
        self.products.get()
    }

    fn apply(&self, ctx: &Ctx, h: &ActiveHamiltonian, vector: &[f64]) -> Result<Vec<f64>> {
        self.products.set(self.products.get() + 1);
        casci::direct::hamiltonian_product(ctx, h, self.sector, vector)
    }

    /// The coupling applied to the rotation vector `x`: the part of the
    /// relaxed Hessian's product the fixed-density Hessian leaves out.
    ///
    /// # Errors
    /// Cancellation, the products' and the densities' own errors, and
    /// [`QError::Numeric`] when a response equation is not solved.
    pub(super) fn product<P: Evaluated>(
        &self,
        ctx: &Ctx,
        point: &P,
        layout: Layout,
        rotations: &[(usize, usize)],
        x: &[f64],
    ) -> Result<Vec<f64>> {
        ctx.check_cancelled()?;
        if self.diagonal.is_empty() {
            return Ok(vec![0.0; x.len()]);
        }
        let states = point.states();
        let m = layout.active;
        let generator = orbital::generator(layout.orbitals, rotations, x);
        let mut derivative = point.active_derivative(layout, &generator);
        derivative.two_body = symmetrised(&derivative.two_body, m);
        derivative.core_energy = 0.0;

        let mut one = Matrix::zeros(m, m);
        let mut two = vec![0.0; m * m * m * m];
        let mut any = false;
        for (index, (weight, state)) in states.iter().enumerate() {
            let image = self.apply(ctx, &derivative, &state.coefficients)?;
            // ⟨J|H′|I⟩ for every averaged state, and the part outside them.
            let overlaps: Vec<f64> = states
                .iter()
                .map(|(_, other)| dot(&other.coefficients, &image))
                .collect();
            let mut right: Vec<f64> = image.iter().map(|value| -value).collect();
            Self::project(&states, &mut right);
            // What symmetry makes zero is left as rounding by the
            // projection; a response is not solved for it.
            if dot(&right, &right) <= NEGLIGIBLE * NEGLIGIBLE * dot(&image, &image) {
                right.fill(0.0);
            }
            let mut response = self.solve(ctx, point, &states, self.energies[index], right)?;
            for (other, ((other_weight, state_j), overlap)) in
                states.iter().zip(&overlaps).enumerate()
            {
                if other == index || other_weight.to_bits() == weight.to_bits() {
                    continue;
                }
                let gap = self.energies[other] - self.energies[index];
                axpy(-overlap / gap, &state_j.coefficients, &mut response);
            }
            if dot(&response, &response) == 0.0 {
                continue;
            }
            any = true;
            // ½[D(I + I′) − D(I − I′)], each side normalised for the
            // contraction and scaled back.
            for sign in [1.0, -1.0] {
                let mut side = state.coefficients.clone();
                axpy(sign, &response, &mut side);
                let squared = dot(&side, &side);
                let length = squared.sqrt();
                for value in &mut side {
                    *value /= length;
                }
                let reference = casci::Reference {
                    active_energy: state.active_energy,
                    energy: state.energy,
                    determinants: state.determinants.clone(),
                    coefficients: side,
                    residual_norm: state.residual_norm,
                    norm_error: state.norm_error,
                };
                let factor = 0.5 * sign * weight * squared;
                let density =
                    casci::one_particle_density_with(ctx, m, self.sector, &reference, self.ci)?;
                one = one
                    .axpy(factor, &density.alpha)?
                    .axpy(factor, &density.beta)?;
                let pair = two_particle_density_with(ctx, m, self.sector, &reference, self.ci)?;
                axpy(factor, &pair, &mut two);
            }
        }
        if !any {
            return Ok(vec![0.0; x.len()]);
        }
        let density = Occupied::response(layout.core, &one, &two);
        let out = point.response_gradient(ctx, rotations, &density)?;
        if out.iter().any(|value| !value.is_finite()) {
            return Err(numeric(
                "the coupled orbital-configuration product is not finite".into(),
            ));
        }
        Ok(out)
    }

    /// Remove the averaged states from `vector`.
    fn project(states: &[(f64, &casci::Reference)], vector: &mut [f64]) {
        for (_, state) in states {
            let overlap = dot(&state.coefficients, vector);
            axpy(-overlap, &state.coefficients, vector);
        }
    }

    /// `(H − energy)·c = right` outside the averaged states, `right` already
    /// projected, by preconditioned conjugate gradients.
    fn solve<P: Evaluated>(
        &self,
        ctx: &Ctx,
        point: &P,
        states: &[(f64, &casci::Reference)],
        energy: f64,
        right: Vec<f64>,
    ) -> Result<Vec<f64>> {
        let size = dot(&right, &right).sqrt();
        let mut solution = vec![0.0; right.len()];
        if size == 0.0 {
            return Ok(solution);
        }
        let tolerance = (RESIDUAL_TOLERANCE * size).max(1e-15);
        let precondition = |residual: &[f64]| -> Vec<f64> {
            let mut out: Vec<f64> = residual
                .iter()
                .zip(&self.diagonal)
                .map(|(value, diagonal)| value / (diagonal - energy).max(PRECONDITIONER_FLOOR))
                .collect();
            Self::project(states, &mut out);
            out
        };
        let mut residual = right;
        let mut scaled = precondition(&residual);
        let mut direction = scaled.clone();
        let mut inner = dot(&residual, &scaled);
        for _ in 0..MAX_ITERATIONS {
            ctx.check_cancelled()?;
            let mut image = self.apply(ctx, point.active(), &direction)?;
            axpy(-energy, &direction, &mut image);
            if let Some(spin) = self.spin {
                // (S² − s(s+1)) twice.
                let determinants = &states[0].1.determinants;
                let m = point.active().one_body.rows();
                let mut once = spin_squared_product(m, self.sector, determinants, &direction)?;
                axpy(-spin, &direction, &mut once);
                let mut twice = spin_squared_product(m, self.sector, determinants, &once)?;
                axpy(-spin, &once, &mut twice);
                axpy(SPIN_PENALTY, &twice, &mut image);
            }
            Self::project(states, &mut image);
            let curvature = dot(&direction, &image);
            if !(curvature.is_finite() && curvature > 0.0) {
                return Err(numeric(format!(
                    "the configuration response of the coupled orbital-configuration step is \
                     singular: a direction of curvature {curvature:e} Eh in H − E outside the \
                     optimised states (a degenerate level, or a state of the same spin below \
                     them); the quasi-newton optimiser does not need this solve"
                )));
            }
            let alpha = inner / curvature;
            axpy(alpha, &direction, &mut solution);
            axpy(-alpha, &image, &mut residual);
            if dot(&residual, &residual).sqrt() <= tolerance {
                Self::project(states, &mut solution);
                return Ok(solution);
            }
            scaled = precondition(&residual);
            let next = dot(&residual, &scaled);
            let beta = next / inner;
            inner = next;
            for (d, z) in direction.iter_mut().zip(&scaled) {
                *d = z + beta * *d;
            }
        }
        Err(numeric(format!(
            "the configuration response of the coupled orbital-configuration step did not \
             converge in {MAX_ITERATIONS} conjugate-gradient iterations (residual tolerance \
             {RESIDUAL_TOLERANCE:e} of the right-hand side); the quasi-newton optimiser does not \
             need this solve"
        )))
    }
}

/// Bytes the coupled step holds beside the applied Hessian's, for a sector
/// of `determinants` determinants in `layout`: eleven vectors over the
/// determinants (the response solve's five, the right-hand side, the image,
/// the two sides of a polarisation, the diagonal and one spare), six `m⁴`
/// and `m²` for the Hamiltonian's derivative and the transition densities,
/// three `o⁴` for the occupied block's derivative and the response density,
/// `n²` for its Fock matrix — and the workspaces of one product of the
/// Hamiltonian with a vector and of one density contraction, which reserve
/// their own. Returned as `[own, nested]`.
pub(super) fn workspace_bytes(
    layout: Layout,
    sector: Sector,
    ci: casci::Solver,
) -> Result<[u64; 2]> {
    let overflow = || QError::InvalidInput {
        field: "corr.casscf".into(),
        message: "workspace byte count overflow".into(),
    };
    let (n, o, m) = (
        layout.orbitals as u128,
        layout.occupied() as u128,
        layout.active as u128,
    );
    let determinants = casci::sector_dimension(layout.active, sector)?;
    let doubles = determinants
        .checked_mul(11)
        .and_then(|x| x.checked_add(m.checked_pow(4)?.checked_add(m * m)?.checked_mul(6)?))
        .and_then(|x| x.checked_add(o.checked_pow(4)?.checked_mul(3)?))
        .and_then(|x| x.checked_add(n.checked_mul(n)?))
        .ok_or_else(overflow)?;
    let own = doubles
        .checked_mul(8)
        .and_then(|x| u64::try_from(x).ok())
        .ok_or_else(overflow)?;
    let product = casci::direct::workspace_bytes(layout.active, sector, 1)?;
    let density = casci::density_workspace_bytes_with(layout.active, sector, ci)?;
    Ok([own, product.max(density)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_averaged_diagonal_is_constant_over_one_spatial_occupation() {
        // Two orbitals, one electron of each spin: the two open-shell
        // determinants share an occupation and so a preconditioner element;
        // the closed ones keep their own.
        let m = 2;
        let mut one_body = Matrix::zeros(m, m);
        one_body.set(0, 0, -1.0);
        one_body.set(1, 1, -0.4);
        let mut two_body = vec![0.0; 16];
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
        two_body[at(0, 0, 0, 0)] = 0.7;
        two_body[at(1, 1, 1, 1)] = 0.6;
        two_body[at(0, 0, 1, 1)] = 0.5;
        two_body[at(1, 1, 0, 0)] = 0.5;
        for (p, q, r, s) in [(0, 1, 1, 0), (1, 0, 0, 1), (0, 1, 0, 1), (1, 0, 1, 0)] {
            two_body[at(p, q, r, s)] = 0.1;
        }
        let h = ActiveHamiltonian {
            one_body,
            two_body,
            core_energy: 0.0,
        };
        // bits: 0 = 0α, 1 = 0β, 2 = 1α, 3 = 1β.
        let determinants = [0b0011, 0b0110, 0b1001, 0b1100];
        let diagonal = averaged_diagonal(&h, &determinants);
        assert!((diagonal[0] - (-2.0 + 0.7)).abs() < 1e-14);
        assert!((diagonal[3] - (-0.8 + 0.6)).abs() < 1e-14);
        // Opposite spins in different orbitals: no exchange.
        assert!((diagonal[1] - (-1.4 + 0.5)).abs() < 1e-14);
        assert_eq!(diagonal[1].to_bits(), diagonal[2].to_bits());
    }

    #[test]
    fn the_spin_product_has_the_expectation_values_of_the_determinant_code() {
        // ⟨v|S²|w⟩ for every pair of a basis follows from the quadratic form
        // on v, w and v + w, which the selected-CI module evaluates
        // independently.
        let ctx = Ctx::new();
        for (m, sector) in [
            (3, Sector { alpha: 2, beta: 1 }),
            (4, Sector { alpha: 2, beta: 2 }),
            (4, Sector { alpha: 3, beta: 1 }),
        ] {
            let mut determinants = Vec::new();
            for state in 0_u64..1 << (2 * m) {
                let alpha = (state & 0x5555_5555_5555_5555).count_ones() as usize;
                let beta = state.count_ones() as usize - alpha;
                if alpha == sector.alpha && beta == sector.beta {
                    determinants.push(state);
                }
            }
            let d = determinants.len();
            let expectation =
                |v: &[f64]| crate::sci::spin_squared(&ctx, m, &determinants, v).expect("spin");
            let mut seed = 0x1234_5678_u64;
            let mut random = || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((seed >> 11) as f64 / (1_u64 << 53) as f64) * 2.0 - 1.0
            };
            for _ in 0..6 {
                let v: Vec<f64> = (0..d).map(|_| random()).collect();
                let w: Vec<f64> = (0..d).map(|_| random()).collect();
                let sum: Vec<f64> = v.iter().zip(&w).map(|(a, b)| a + b).collect();
                let image = spin_squared_product(m, sector, &determinants, &w).expect("product");
                // The determinant code adds S_z(S_z + 1) once whatever the
                // norm, so the polarisation isolates S₋S₊ less half of it.
                let projection = 0.5 * (sector.alpha as f64 - sector.beta as f64);
                let constant = projection * (projection + 1.0);
                let mixed = 0.5 * (expectation(&sum) - expectation(&v) - expectation(&w));
                let flips = dot(&v, &image) - constant * dot(&v, &w);
                assert!(
                    (flips - (mixed + 0.5 * constant)).abs() < 1e-12,
                    "{m} {sector:?}: {flips} against {mixed}"
                );
            }
        }
    }

    #[test]
    fn the_symmetrised_array_has_the_eight_images_equal() {
        let m = 3;
        let mut state = 17_u64;
        let two: Vec<f64> = (0..m * m * m * m)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 11) as f64 / (1_u64 << 53) as f64
            })
            .collect();
        let out = symmetrised(&two, m);
        let at = |p: usize, q: usize, r: usize, s: usize| out[((p * m + q) * m + r) * m + s];
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        let value = at(p, q, r, s);
                        for image in [at(q, p, r, s), at(p, q, s, r), at(r, s, p, q)] {
                            assert!((value - image).abs() < 1e-15);
                        }
                    }
                }
            }
        }
    }
}
