//! The square-lattice Fermi–Hubbard model as a resource-estimation target.
//!
//! The Hubbard model is the one materials Hamiltonian whose fault-tolerant
//! cost has been tabulated by more than one group with the formulas printed
//! beside the numbers, which is why it is the first materials cost model here:
//! every figure these modules return can be held to a published table row.
//!
//! This file holds what the cost models share — the lattice, and the three
//! free-fermion quantities their formulas are written in. [`trotter`] is the
//! product-formula route (Kivlichan *et al.* 2020; Campbell 2022) and
//! [`qubitization`] the walk-operator route (Babbush *et al.* 2018);
//! [`block_encoding`] constructs the block encoding that route costs, as a
//! circuit, for instances small enough to check on a state vector.
//!
//! # The Hamiltonian, and the lattice it is on
//!
//! ```text
//! H = −τ Σ_⟨i,j⟩,σ (a†_iσ a_jσ + h.c.) + u Σ_i n_i↑ n_i↓
//! ```
//!
//! on an `L × L` square lattice with **periodic** boundary conditions and both
//! spin species, so `2L²` spin orbitals. That is the model all three sources
//! cost, and nothing else is offered: an open boundary, a rectangular lattice,
//! a next-nearest-neighbour hop or a general downfolded hopping matrix changes
//! the commutator norms the Trotter bounds are built from and the term
//! multiplicities the one-norm is built from, and no source read for this
//! module tabulates those cases.
//!
//! # What is computed here rather than transcribed
//!
//! Campbell's error constants are written in terms of two free-fermion norms
//! that his Table III tabulates to two figures for fifteen lattice sizes. Both
//! are *definitions* — Schatten one-norms of explicit matrices — so they are
//! computed, exactly, for any size, and the table is what the tests hold the
//! computation to:
//!
//! - [`hopping_norm`], `‖H_h‖/τ = ‖R̃‖₁` with `R̃` the adjacency matrix of the
//!   periodic lattice (Campbell Eq. (A9) and the caption of Table III). The
//!   adjacency matrix of a torus is diagonal in plane waves with eigenvalues
//!   `2cos(2πa/L) + 2cos(2πb/L)`, so the norm is a sum of `L²` absolute values
//!   and no eigensolver is involved.
//! - [`plaquette_commutator_norm`], `‖[[R^p, R^g], R^g]‖₁/τ³` for the pink/gold
//!   plaquette colouring of Campbell's Fig. 1 (Eqs. (D9)–(D10)). Both colour
//!   classes are invariant under translation by two sites, so the commutator
//!   block-diagonalises over the `(L/2)²` crystal momenta of a four-site cell
//!   and the norm is a sum over `4×4` Hermitian blocks. The tests rebuild the
//!   `L² × L²` real-space matrices independently and require agreement.
//!
//! [`nonzero_kinetic_modes`] counts the plane waves whose kinetic energy is not
//! zero, which is the number of rotations a split-operator step spends on the
//! hopping term once zero rotations are dropped (Kivlichan App. D.3).

pub mod block_encoding;
pub mod qubitization;
pub mod trotter;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

/// Smallest lattice side the transcribed formulas are stated for.
///
/// Campbell's corollary `‖T_i‖ = 4τ` needs every site to have four distinct
/// neighbours ("whenever `L ≥ 4`"), and the one-norm of Babbush *et al.* counts
/// `2N` distinct hopping bonds, which a `2 × 2` torus does not have.
pub const MIN_SIDE: usize = 4;

/// Largest lattice side accepted. `2L²` spin orbitals at this size is two
/// million qubits; the bound keeps every `L²` product far inside `f64`'s exact
/// integers and the free-fermion sums to a few million terms.
pub const MAX_SIDE: usize = 1024;

/// An `L × L` periodic square-lattice Hubbard model with spin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lattice {
    /// Sites per side, `L`.
    pub side: usize,
    /// Hopping amplitude `τ` (`t` in Babbush *et al.*), in the energy unit the
    /// caller chooses; every energy in a result is in the same unit.
    pub hopping: f64,
    /// On-site repulsion `u`, same unit; the sources assume `u > 0`.
    pub interaction: f64,
}

impl Lattice {
    /// Sites, `L²`.
    #[must_use]
    pub fn sites(&self) -> u64 {
        (self.side as u64) * (self.side as u64)
    }

    /// Spin orbitals, `N = 2L²`: the system register of every cost model here.
    #[must_use]
    pub fn spin_orbitals(&self) -> u64 {
        2 * self.sites()
    }

    /// Refuse a lattice outside the domain the sources state.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a side outside
    /// [`MIN_SIDE`]`..=`[`MAX_SIDE`], or a hopping or interaction that is not
    /// positive and finite.
    pub fn validate(&self) -> Result<()> {
        if !(MIN_SIDE..=MAX_SIDE).contains(&self.side) {
            return Err(QError::InvalidInput {
                field: "hubbard.side".into(),
                message: format!(
                    "lattice side {}; the transcribed formulas are stated for a periodic L x L \
                     lattice with every site having four distinct neighbours, L >= {MIN_SIDE}, \
                     and this module stops at L = {MAX_SIDE}",
                    self.side
                ),
            });
        }
        for (name, value) in [("hopping", self.hopping), ("interaction", self.interaction)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(QError::InvalidInput {
                    field: format!("hubbard.{name}"),
                    message: format!(
                        "{name} {value} must be positive and finite; the sources assume a \
                         repulsive model with a nonzero hop"
                    ),
                });
            }
        }
        Ok(())
    }
}

fn check_side(side: usize) -> Result<()> {
    if (MIN_SIDE..=MAX_SIDE).contains(&side) {
        Ok(())
    } else {
        Err(QError::InvalidInput {
            field: "hubbard.side".into(),
            message: format!("lattice side {side} is outside {MIN_SIDE}..={MAX_SIDE}"),
        })
    }
}

/// `‖H_h‖/τ`: the Schatten one-norm of the adjacency matrix of the periodic
/// `L × L` lattice, `Σ_{a,b} |2cos(2πa/L) + 2cos(2πb/L)|`.
///
/// Campbell Eq. (A9) gives `‖H_h‖ = ‖R‖₁` for two spin sectors sharing one
/// hopping matrix `R`, and the caption of his Table III evaluates it as
/// `τ‖R̃‖₁`. Summed serially in a fixed order, so the value is reproducible.
///
/// # Errors
/// [`QError::InvalidInput`] for a side outside [`MIN_SIDE`]`..=`[`MAX_SIDE`].
pub fn hopping_norm(side: usize) -> Result<f64> {
    check_side(side)?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "side is at most MAX_SIDE, far below 2^53"
    )]
    let cosines: Vec<f64> = (0..side)
        .map(|a| (std::f64::consts::TAU * a as f64 / side as f64).cos())
        .collect();
    let mut norm = 0.0;
    for ca in &cosines {
        for cb in &cosines {
            norm += (2.0 * ca + 2.0 * cb).abs();
        }
    }
    Ok(norm)
}

/// Plane waves of one spin sector whose kinetic energy is not zero.
///
/// `cos x + cos y = 0` exactly when `y = π ± x`, so on an even lattice the
/// zero modes are `b ≡ L/2 ± a (mod L)` — two per `a`, coinciding at `a = 0`
/// and `a = L/2` — which is `2L − 2` of the `L²` modes; an odd lattice has
/// none. Integer arithmetic, so no floating-point zero test is involved.
///
/// # Errors
/// [`QError::InvalidInput`] for a side outside [`MIN_SIDE`]`..=`[`MAX_SIDE`].
pub fn nonzero_kinetic_modes(side: usize) -> Result<u64> {
    check_side(side)?;
    let l = side as u64;
    let zeros = if l.is_multiple_of(2) { 2 * l - 2 } else { 0 };
    Ok(l * l - zeros)
}

/// A `4 × 4` complex matrix as `[re, im]` pairs: the Bloch block of one
/// plaquette colour class.
type Block = [[[f64; 2]; 4]; 4];

fn block_mul(a: &Block, b: &Block) -> Block {
    let mut out = [[[0.0; 2]; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            for k in 0..4 {
                entry[0] += a[i][k][0] * b[k][j][0] - a[i][k][1] * b[k][j][1];
                entry[1] += a[i][k][0] * b[k][j][1] + a[i][k][1] * b[k][j][0];
            }
        }
    }
    out
}

fn block_commutator(a: &Block, b: &Block) -> Block {
    let ab = block_mul(a, b);
    let ba = block_mul(b, a);
    let mut out = [[[0.0; 2]; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = [ab[i][j][0] - ba[i][j][0], ab[i][j][1] - ba[i][j][1]];
        }
    }
    out
}

/// `‖[[R^p, R^g], R^g]‖₁/τ³` for the plaquette colouring of the periodic
/// `L × L` lattice, `L` even (Campbell Eqs. (D9)–(D10), Table III row two).
///
/// The pink class holds the plaquettes with an (even, even) corner and the
/// gold class those with an (odd, odd) corner, so every edge is in exactly one
/// plaquette (Campbell Fig. 1). With the four-site cell `{0,1}²` the pink
/// class is the cell's own four edges and the gold class the four edges
/// leaving it, which pick up the Bloch phases `e^{±iθ_x}`, `e^{±iθ_y}` at
/// crystal momentum `θ = 4π(m, n)/L`. The nested commutator of the two
/// `4 × 4` blocks is Hermitian; its eigenvalues are found by embedding it as
/// the real symmetric `8 × 8` matrix `[[A, −B], [B, A]]`, which has each one
/// twice.
///
/// # Errors
/// [`QError::InvalidInput`] for an odd side or one outside
/// [`MIN_SIDE`]`..=`[`MAX_SIDE`]; [`QError::Cancelled`] if `ctx` is cancelled;
/// and whatever the `8 × 8` eigensolver returns.
pub fn plaquette_commutator_norm(ctx: &Ctx, side: usize) -> Result<f64> {
    check_side(side)?;
    if !side.is_multiple_of(2) {
        return Err(QError::InvalidInput {
            field: "hubbard.side".into(),
            message: format!(
                "lattice side {side} is odd; the plaquette colouring puts every edge in exactly \
                 one plaquette only on an even periodic lattice (Campbell 2022, Sec. III)"
            ),
        });
    }
    // Cell site (x, y) has index x + 2y.
    let site = |x: usize, y: usize| x + 2 * y;
    let mut pink: Block = [[[0.0; 2]; 4]; 4];
    for (a, b) in [
        (site(0, 0), site(1, 0)),
        (site(0, 1), site(1, 1)),
        (site(0, 0), site(0, 1)),
        (site(1, 0), site(1, 1)),
    ] {
        pink[a][b][0] = 1.0;
        pink[b][a][0] = 1.0;
    }
    let cells = side / 2;
    let mut norm = 0.0;
    for m in 0..cells {
        ctx.check_cancelled()?;
        for n in 0..cells {
            #[expect(
                clippy::cast_precision_loss,
                reason = "indices are below MAX_SIDE, far below 2^53"
            )]
            let (theta_x, theta_y) = (
                std::f64::consts::TAU * m as f64 / cells as f64,
                std::f64::consts::TAU * n as f64 / cells as f64,
            );
            let mut gold: Block = [[[0.0; 2]; 4]; 4];
            // (1, y) hops to (0, y) of the next cell in x; (x, 1) to (x, 0) of
            // the next cell in y.
            for (a, b, theta) in [
                (site(1, 0), site(0, 0), theta_x),
                (site(1, 1), site(0, 1), theta_x),
                (site(0, 1), site(0, 0), theta_y),
                (site(1, 1), site(1, 0), theta_y),
            ] {
                gold[a][b] = [theta.cos(), theta.sin()];
                gold[b][a] = [theta.cos(), -theta.sin()];
            }
            let nested = block_commutator(&block_commutator(&pink, &gold), &gold);
            let mut embedded = Matrix::zeros(8, 8);
            #[expect(
                clippy::needless_range_loop,
                reason = "each entry is read with its transpose, so both indices are needed"
            )]
            for i in 0..4 {
                for j in 0..4 {
                    // Symmetrised over (i, j) so rounding in the products
                    // cannot make the embedding fail the solver's symmetry test.
                    let re = 0.5 * (nested[i][j][0] + nested[j][i][0]);
                    let im = 0.5 * (nested[i][j][1] - nested[j][i][1]);
                    embedded.set(i, j, re);
                    embedded.set(i + 4, j + 4, re);
                    embedded.set(i + 4, j, im);
                    embedded.set(i, j + 4, -im);
                }
            }
            let (eigenvalues, _) = eigh(ctx, &embedded)?;
            // Each eigenvalue of the 4 x 4 block appears twice in the embedding.
            norm += 0.5 * eigenvalues.iter().map(|e| e.abs()).sum::<f64>();
        }
    }
    Ok(norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_four_by_four_hopping_norm_is_twenty_four_by_hand() {
        // cos values 1, 0, -1, 0: the sum of |c_a + c_b| over sixteen pairs is
        // twelve, doubled. Campbell Table III, first column.
        assert!((hopping_norm(4).unwrap() - 24.0).abs() < 1e-12);
    }

    #[test]
    fn zero_modes_are_counted_by_the_closed_form_and_by_enumeration() {
        for side in [4_usize, 5, 6, 8, 9, 12, 16] {
            // Enumerate in exact integer arithmetic: cos(2 pi a/L) + cos(2 pi b/L)
            // vanishes iff b = L/2 +- a mod L, which needs L even.
            let mut nonzero = 0_u64;
            for a in 0..side {
                for b in 0..side {
                    let zero = side.is_multiple_of(2)
                        && ((2 * b) % (2 * side) == (side + 2 * a) % (2 * side)
                            || (2 * b + 2 * a) % (2 * side) == side % (2 * side));
                    if !zero {
                        nonzero += 1;
                    }
                }
            }
            assert_eq!(nonzero_kinetic_modes(side).unwrap(), nonzero, "L = {side}");
        }
        assert_eq!(nonzero_kinetic_modes(4).unwrap(), 10);
        assert_eq!(nonzero_kinetic_modes(8).unwrap(), 50);
        assert_eq!(nonzero_kinetic_modes(16).unwrap(), 226);
    }

    #[test]
    fn lattices_outside_the_stated_domain_are_refused() {
        let ctx = Ctx::new();
        assert_eq!(hopping_norm(3).unwrap_err().code(), "INVALID_INPUT");
        assert_eq!(
            hopping_norm(MAX_SIDE + 1).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            plaquette_commutator_norm(&ctx, 5).unwrap_err().code(),
            "INVALID_INPUT"
        );
        for bad in [
            Lattice {
                side: 2,
                hopping: 1.0,
                interaction: 4.0,
            },
            Lattice {
                side: 8,
                hopping: 0.0,
                interaction: 4.0,
            },
            Lattice {
                side: 8,
                hopping: 1.0,
                interaction: f64::NAN,
            },
            Lattice {
                side: 8,
                hopping: 1.0,
                interaction: -4.0,
            },
        ] {
            assert_eq!(bad.validate().unwrap_err().code(), "INVALID_INPUT");
        }
    }

    #[test]
    fn a_cancelled_context_stops_the_commutator_sum() {
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert_eq!(
            plaquette_commutator_norm(&ctx, 8).unwrap_err().code(),
            "CANCELLED"
        );
    }
}
