//! The independent-particle polarisation of a Bloch set in plane waves,
//! static or at imaginary frequencies: what the electrons outside a model
//! screen its interactions with.
//!
//! # Definition and conventions
//!
//! The mesh makes the states periodic over the Born–von Kármán supercell of
//! `N_k` cells and volume `Ω_sc = N_k Ω`; with them normalised on it, the
//! static (`ω = 0`) density response of non-interacting electrons is
//!
//! ```text
//! χ⁰(r, r') = 2 Σ_{i ≠ j} (f_i − f_j)/(ε_i − ε_j) ψ_i*(r) ψ_j(r) ψ_j*(r') ψ_i(r') ,
//! ```
//!
//! the sum over **ordered** pairs of states `i = (n, k)`, `j = (m, k')`, the
//! occupations `f` per spin state in `[0, 1]` and the factor two the spin
//! degeneracy. A two-point function is expanded as
//! `F(r, r') = (1/Ω_sc) Σ_q Σ_{GG'} exp(i(q+G)·r) F_{GG'}(q) exp(−i(q+G')·r')`,
//! in which an operator product is a matrix product, the Coulomb interaction
//! is `v_{GG'}(q) = δ_{GG'} 4π/|q+G|²`, and
//!
//! ```text
//! P_{GG'}(q) = (2/(N_k Ω)) Σ_k Σ_{nm} (f_nk − f_m,k+q)/(ε_nk − ε_m,k+q)
//!                                      M^{nm}_G(k,q) [M^{nm}_{G'}(k,q)]* ,
//! M^{nm}_G(k,q) = ⟨ψ_nk| exp(−i(q+G)·r) |ψ_m,k+q⟩
//!               = (1/Ω) ∫_cell u_nk*(r) exp(−iG·r) u_m,k+q(r) d³r ,
//! ```
//!
//! in Hartree⁻¹ Bohr⁻³. This is
//! `P_{GG'}(q) = (1/Ω_sc) ∫∫ exp(−i(q+G)·r) χ⁰(r, r') exp(i(q+G')·r')` with
//! `χ⁰` inserted: for a pair `i = (n, k)`, `j = (m, k+q)` the integral over
//! `r` is `M^{nm}_G`, the integral over `r'` is the conjugate of
//! `M^{nm}_{G'}`, pairs with another `k'` integrate to zero, and `1/Ω_sc`
//! with the spin factor is the prefactor. The matrix is Hermitian. Written
//! with the conjugate on the first factor instead, as it often is, it is the
//! transpose: the same matrix under the opposite sign convention of the
//! expansion.
//!
//! # How it is computed
//!
//! The matrix elements of a pair are obtained in one of two ways
//! ([`Elements`]), which agree to rounding and are tested against each other
//! and against a third, independent sum:
//!
//! - **by transform**: the periodic part of every state is put on the cell
//!   grid by one inverse transform; the product `u_nk* u_m,k'` is transformed
//!   back and read at `G + G₀`, where `k + q = k' + G₀` folds the sum into the
//!   mesh (`u_{m,k'+G₀} = exp(−iG₀·r) u_{mk'}`, [`crate::bloch`]). Nothing is
//!   aliased when the grid holds the span of the plane waves of a state plus
//!   the largest `G + G₀` read, which is checked. `N_r log N_r` per pair;
//! - **by coefficients**: `M^{nm}_G = Σ_{G₁} c_nk(G₁)* c_mk'(G₁ + G + G₀)`,
//!   the same sum [`crate::overlaps`] uses at `G = 0`. `N_G N_pw` per pair,
//!   and exact on any grid.
//!
//! [`Elements::Automatic`] takes the cheaper by those two counts — and the
//! sum over coefficients wherever the grid could not hold the transform — a
//! choice that depends on the sizes of the problem and on nothing else.
//!
//! Only the **forward** pairs are computed — the donor `i` more occupied
//! than the acceptor `j`. The reverse pairs follow from the identity
//! `M^{nm}_G(k,q) = [M^{mn}_{−G}(k+q, −q)]*`, which holds for any states:
//!
//! ```text
//! P_{GG'}(q) = P^fwd_{GG'}(q) + [P^fwd_{−G,−G'}(−q)]* .
//! ```
//!
//! **Time-reversal symmetry is not used**: with it the two terms are equal,
//! and assuming so would be wrong for states that lack it. Every weight of a
//! forward pair is negative, so `P` is negative semidefinite by construction.
//!
//! # Plane waves and the cutoff
//!
//! At mesh point `q` the basis is every `G` with `|q+G|²/2 ≤ E_eps`, ordered
//! by `|q+G|²` and then by components, so the matrix at a lower cutoff is a
//! leading block of the matrix at a higher one ([`Polarisation::truncated`]).
//! No matrix may exceed [`MAX_PLANE_WAVES`] rows.
//!
//! At `q = 0` the basis contains `G = 0`. Its row and column are sums of
//! `⟨u_nk|u_mk⟩` between different states and vanish for orthonormal states —
//! charge conservation — so they hold only the orthonormality defect of the
//! supplied states. They are left as computed; the limit `q → 0` of the head
//! and wings is taken by [`crate::head`], from the same pairs, and
//! [`crate::crpa`] says how it is used.
//!
//! # Occupations
//!
//! A state is *empty* or *full* when its occupation is within
//! [`OCCUPATION_TOLERANCE`] of zero or one, *partial* otherwise. Occupations
//! enter the weights as they are; the classes decide which pairs exist:
//!
//! - full or partial to empty, and full to partial, are transitions with
//!   weight `(f_i − f_j)/(ε_i − ε_j)`;
//! - two empty or two full states do not form a pair. With fixed filling the
//!   weight is zero; with smearing it is the tail of the smearing function,
//!   at most the tolerance over the width;
//! - two partial states are a Fermi surface (below).
//!
//! Occupations outside `[0, 1]` (Methfessel–Paxton, cold smearing) are
//! refused.
//!
//! # Metals: the Fermi surface
//!
//! **Without an occupation function** ([`crate::bloch::Smearing`]) every
//! transition must cross a gap of at least [`GAP_FLOOR`], and a partially
//! filled band is accepted only in the *target* group below, where every pair
//! it forms with another partial state is removed: the polarisation of a
//! metal is refused, because the limit of `(f_i − f_j)/(ε_i − ε_j)` for
//! states of equal energy is the derivative of a function the occupations
//! alone do not give.
//!
//! **With one** (a smeared ground state from [`crate::bloch::run`], or
//! [`crate::bloch::Bloch::with_smearing`]) the polarisation of a metal is
//! computed at the mesh it is given — the Lindhard function of the bands,
//! with the matrix elements of the states:
//!
//! - every pair of partial states with different occupations is a forward
//!   transition from the more occupied, with the weight above. Two partial
//!   states of equal occupation (and so equal energy) form one pair, whose
//!   donor is the first in the order (mesh point, band) — the order only
//!   decides which of the two ordered pairs is computed as forward, the
//!   other following from the reverse identity;
//! - a transition across less than [`DEGENERATE_FRACTION`] of the width is
//!   given its limit, `∂f/∂ε` at the mean energy, instead of a ratio of two
//!   nearly equal differences (the error of either form is then below
//!   `1e-10` of the weight);
//! - at `q = 0` a partial state forms a pair with **itself**: the intraband
//!   (Fermi-surface) term `∂f/∂ε |M^{nn}_G(k,0)|²`, the limit `q → 0` of the
//!   intraband transitions, which does not depend on the direction of
//!   approach. It is its own reverse, so it enters the forward sum with half
//!   its weight. Its `G = 0` element is `∂f/∂ε` (the states are normalised),
//!   so the `G = 0` row and column at `q = 0` of a metal hold
//!   `(2/(N_kΩ)) Σ ∂f/∂ε`, minus the density of states at the Fermi level
//!   per volume, and the rest of that row the Fermi-surface wings. Those are
//!   exactly the limits `q → 0` of the intraband head and wings at `ω = 0`:
//!   `P_00(q)` tends to that constant while `4π/q²` diverges (Thomas–Fermi),
//!   and [`crate::crpa`] screens a metal's `Q = 0` term and its `q = 0` body
//!   with this row (*Metals* there); its k·p head, which
//!   [`crate::head`] computes for insulators, is refused for a metal;
//! - the gap floor does not apply: transitions across any gap enter with
//!   their weight, which is never positive because the occupations are those
//!   of a decreasing function of the energy (checked).
//!
//! For a set with no partially filled state outside the target the pairs and
//! weights are those without the function, bit for bit: an insulator is
//! unchanged by it.
//!
//! # The target group
//!
//! [`Controls::target`] lists band indices; a pair with donor and acceptor
//! both in the list is left out. This is the constrained polarisation
//! `P_r = P − P_d` of Aryasetiawan et al. for a target that is a group of
//! bands; an empty list gives the full `P`.
//!
//! For an entangled subspace [`ladder_projected`] takes instead the weight
//! `p_nk ∈ [0, 1]` of every state in the subspace and multiplies each
//! transition by `1 − p_nk p_mk'`, the probability that it does not take place
//! inside the subspace (Şaşıoğlu, Friedrich and Blügel 2011). A transition
//! between two states wholly in the subspace (to [`SUBSPACE_TOLERANCE`]) is
//! removed, and a partially filled state must lie wholly in it. Weights of
//! exactly zero and one reproduce the target-group sum bit for bit. The counts of kept and removed
//! pairs are returned. A group that is completely full or completely empty
//! has no internal transitions, so nothing is removed and `P_r = P`.
//!
//! # Imaginary frequencies
//!
//! At an imaginary frequency `iω` the weight of an ordered pair becomes
//! `(f_i − f_j)/(ε_i − ε_j + iω)`. A forward pair with gap `Δ = ε_j − ε_i`
//! and static weight `w = (f_i − f_j)/(ε_i − ε_j)` then carries
//! `w Δ/(Δ − iω) = w (s + i t)`, with `s = Δ²/(Δ² + ω²)` and
//! `t = ωΔ/(Δ² + ω²)`, and its reverse the conjugate. The reverse identity
//! still holds, so `P(q, iω) = H + iD` with
//!
//! ```text
//! H_{GG'} = F^s_{GG'}(q) + [F^s_{−G,−G'}(−q)]* ,  D_{GG'} = F^t_{GG'}(q) − [F^t_{−G,−G'}(−q)]* ,
//! ```
//!
//! `F^s` and `F^t` the forward sums with weights `w s` and `w t`. Both are
//! Hermitian; `H` is negative semidefinite and falls in magnitude with `ω`
//! term by term (`s` decreases from one to zero), and `D` is the part odd in
//! `ω`. The response `χ⁰(r, r', iω)` is real for any states, and `D` vanishes
//! for states with time-reversal symmetry (pairing `k` with `−k` makes the
//! two terms of `D` equal) — which every state this crate accepts has, since
//! spin-polarised ground states are refused. [`imaginary`] returns `H` and
//! the size of `D` relative to it, measured; [`crate::frequency`] refuses a
//! set whose `D` is not negligible. At `ω = 0`, `s = 1` and `t = 0` exactly,
//! so the static matrix is reproduced bit for bit. A transition across a gap
//! of zero — the intraband term of a metal — has `s = 0` at every `ω > 0`:
//! the Fermi-surface term is purely static.
//!
//! # Complex frequencies: the real axis, and the odd part kept
//!
//! [`response`] evaluates the same sum at any `z` of the upper half-plane:
//! `z = iω` as above, or `z = ω + iη` just above the real axis, the
//! retarded response with a stated broadening `η > 0` (time dependence
//! `exp(−iωt)`). A forward pair now carries `a = Δ/(Δ − z)` and its reverse
//! `b = Δ/(Δ + z)`, which are no longer conjugate. With the even part
//! `e = (a + b)/2 = Δ²/(Δ² − z²)` and the odd part
//! `o = (a − b)/2 = Δz/(Δ² − z²)`, each split into real and imaginary parts,
//! the reverse identity gives
//!
//! ```text
//! P(q, z) = H(e_r) + i H(e_i) + D(o_r) + i D(o_i) ,
//! H(x) = F^x(q) + [F^x_{−G,−G'}(−q)]* ,   D(x) = F^x(q) − [F^x_{−G,−G'}(−q)]* ,
//! ```
//!
//! four Hermitian matrices from forward sums with real weights `w x`. On the
//! imaginary axis `e = s`, `o = it`, and this is `H + iD` above. Nothing is
//! assumed of the states: the odd parts, which vanish with time-reversal
//! symmetry, are kept (and measured, as [`Response::odd`]), so `P(q, z)` is
//! a general complex matrix. On the real axis `H(e_i)` is the absorptive
//! part: for `ω > 0` every `e_i = 2ωηΔ²/|Δ² − z²|² > 0` multiplies a negative
//! weight, so `H(e_i)` is negative semidefinite — `Im P_GG(ω + iη) ≤ 0`, the
//! sign of a retarded response that absorbs. At `ω = 0` the real axis is the
//! imaginary axis at `iη`, with one exception for a metal (below). Exactly
//! at `z = 0` the real axis is not evaluated: the static response is
//! [`run`]. A pair across a gap of zero — the intraband term of a metal at
//! `q = 0` — carries nothing at any `z ≠ 0`; its limit `q → 0` at finite
//! `z` is the Drude term of [`crate::head::response`].
//!
//! **The exception: Fermi-surface pairs at `ω = 0` on the real axis.** The
//! Drude head of [`crate::spectral`] is the limit `q → 0` of Mermin's
//! number-conserving relaxation form, `Ω²/(ω(ω + iη))`, not of the
//! broadened Lindhard function; at `ω = 0` that form is the **static**
//! response for any `η`. The pairs it governs — the Fermi-surface pairs,
//! across less than [`DEGENERATE_FRACTION`] of the smearing width (the
//! intraband term at `q = 0`, two degenerate partial states at one mesh
//! point, two partial states of equal energy at different mesh points) —
//! therefore carry their static weight at `ω = 0` on the real axis, while
//! every other pair carries its weight at `iη`. So as `η → 0` the real axis
//! at `ω = 0` tends to the static polarisation of a metal, Fermi-surface
//! term included, at the rate `η²/Δ²` of the smallest other gap `Δ`
//! (without it a pair across a gap of exactly zero would never reach its
//! static weight). At `ω > 0` such a pair still carries nothing: the
//! approach `ω → 0⁺` at fixed `η` is the dynamical limit, which differs
//! from the static one by the order of the limits `q → 0` and `ω → 0`. An
//! insulator has no such pair and is unchanged.
//!
//! # Determinism
//!
//! Mesh points are processed in parallel, each one serially in a fixed order,
//! and collected in index order: results do not depend on the thread count.

use std::collections::HashMap;

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{
    complex::Complex,
    fft::{Direction, Plan},
};
use rayon::prelude::*;

use crate::{
    CMatrix,
    bloch::{Bloch, Smearing, mesh_coordinates},
    linear::{dot3, invalid, numeric, unsupported},
    overlaps::neighbour,
};

/// Largest number of plane waves `q + G` at one mesh point: the dimension of
/// the largest matrix built here and factorised by [`crate::crpa`].
pub const MAX_PLANE_WAVES: usize = 2048;

/// Distance from zero or one within which an occupation is empty or full.
pub const OCCUPATION_TOLERANCE: f64 = 1e-8;

/// Smallest accepted gap `ε_j − ε_i` of a transition, in Hartree.
pub const GAP_FLOOR: f64 = 1e-6;

/// Distance from one within which a state lies wholly in a subspace, and
/// from `[0, 1]` within which a weight is accepted
/// ([`ladder_projected`]).
pub const SUBSPACE_TOLERANCE: f64 = 1e-8;

/// Fraction of the smearing width below which the gap of a transition is
/// treated as zero: its weight is then `∂f/∂ε` at the mean energy. The
/// midpoint derivative is wrong by about `(Δ/σ)²/24` and the ratio of
/// differences by about `1e-16 σ/Δ`; at `Δ = 1e-5 σ` both are near `1e-11`.
pub const DEGENERATE_FRACTION: f64 = 1e-5;

/// Largest number of imaginary frequencies computed in one pass.
pub const MAX_FREQUENCIES: usize = 64;

/// Largest box of integer vectors searched for the plane waves of one mesh
/// point.
const SEARCH_LIMIT: u64 = 1 << 24;

/// How the matrix elements of a pair of states are obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Elements {
    /// Whichever of the two is cheaper: by coefficients when
    /// `N_G N_pw ≤ N_r log₂ N_r` for the largest basis `N_G`, the largest
    /// number of plane waves `N_pw` of a state and the cell grid `N_r`, and
    /// also when the cell grid cannot resolve what the transform would read.
    #[default]
    Automatic,
    /// A transform of the product of two periodic parts on the cell grid.
    Transform,
    /// A sum over products of plane-wave coefficients.
    Coefficients,
}

/// What to compute.
#[derive(Debug, Clone, PartialEq)]
pub struct Controls {
    /// Number of lowest bands of the Bloch set that enter the sum.
    pub bands: usize,
    /// The dielectric cutoff `E_eps` on `|q+G|²/2`, in Hartree.
    pub cutoff: f64,
    /// Band indices of the target group, strictly ascending: transitions with
    /// both states in it are removed. Empty for the full polarisation.
    pub target: Vec<usize>,
    /// How matrix elements are obtained.
    pub elements: Elements,
}

/// The plane waves `q + G` of one mesh point inside a cutoff.
#[derive(Debug, Clone, PartialEq)]
pub struct Sphere {
    /// Integer reciprocal vectors `G`, by increasing `|q+G|²`, then by
    /// components.
    pub vectors: Vec<[i32; 3]>,
    /// `|q+G|²` in Bohr⁻², in the same order.
    pub squares: Vec<f64>,
}

/// Where in the complex frequency plane a polarisation is evaluated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Axis {
    /// `z = iω`: the imaginary axis, where the response is smooth.
    Imaginary,
    /// `z = ω + iη`: just above the real axis, the retarded response with a
    /// broadening `η` in Hartree, positive and finite.
    Real {
        /// `η` in Hartree.
        broadening: f64,
    },
}

/// The polarisation at one point `z` of the complex frequency plane with
/// nothing assumed of the states (see the module docs, *Complex
/// frequencies*).
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    /// `ω` in Hartree: `z = iω` or `z = ω + iη` by [`Response::axis`].
    pub frequency: f64,
    /// The axis, with its broadening on the real one.
    pub axis: Axis,
    /// `P(q, z)` on every mesh point, the even and the odd part together:
    /// **general complex matrices**, not Hermitian (which
    /// [`crate::crpa::screen`] refuses). Its counts are those of the static
    /// sum.
    pub polarisation: Polarisation,
    /// Largest modulus of an element of the odd part, relative to the
    /// largest of the two halves it is the difference of, as
    /// [`Imaginary::odd`]: the measured departure of the states from
    /// time-reversal symmetry. Kept in [`Response::polarisation`], not
    /// dropped.
    pub odd: f64,
}

/// The polarisation at one mesh point.
#[derive(Debug, Clone, PartialEq)]
pub struct QPoint {
    /// Integer reciprocal vectors `G` of the basis.
    pub vectors: Vec<[i32; 3]>,
    /// `|q+G|²` in Bohr⁻².
    pub squares: Vec<f64>,
    /// `P_{GG'}(q)` in Hartree⁻¹ Bohr⁻³, Hermitian.
    pub matrix: CMatrix,
}

/// The static polarisation on every point of the mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct Polarisation {
    /// Mesh divisions.
    pub mesh: [usize; 3],
    /// Number of bands that entered the sum.
    pub bands: usize,
    /// The dielectric cutoff in Hartree.
    pub cutoff: f64,
    /// The target group whose internal transitions were removed; for a
    /// projected polarisation ([`ladder_projected`]), the bands with any
    /// weight in the subspace.
    pub target: Vec<usize>,
    /// Cell volume in Bohr³.
    pub cell_volume: f64,
    /// One entry per mesh point `q`, in mesh order.
    pub points: Vec<QPoint>,
    /// Number of forward transitions summed, over all `q` and `k`.
    pub kept: usize,
    /// Number of forward transitions removed because both states are in the
    /// target group.
    pub removed: usize,
    /// Smallest gap `ε_j − ε_i` among the transitions summed, in Hartree;
    /// infinite when there is none. For a metal (states with an occupation
    /// function) zero for the intraband terms, and possibly a rounding below
    /// zero for a pair of degenerate states.
    pub smallest_gap: f64,
}

impl Polarisation {
    /// The polarisation at the lower cutoff `cutoff`: the leading block of
    /// every matrix. Identical to what [`run`] returns for that cutoff.
    ///
    /// # Errors
    /// Refuses a cutoff that is not positive or exceeds the one computed.
    pub fn truncated(&self, cutoff: f64) -> Result<Self> {
        if !(cutoff > 0.0 && cutoff <= self.cutoff) {
            return Err(invalid(
                "wannier.polarisation.cutoff",
                format!(
                    "a truncation to {cutoff} Ha must be positive and at most the computed {} Ha",
                    self.cutoff
                ),
            ));
        }
        let points = self
            .points
            .iter()
            .map(|point| {
                let count = point
                    .squares
                    .iter()
                    .take_while(|square| 0.5 * **square <= cutoff)
                    .count();
                let mut matrix = CMatrix::zeros(count, count);
                for column in 0..count {
                    for row in 0..count {
                        matrix.set(row, column, point.matrix.get(row, column));
                    }
                }
                QPoint {
                    vectors: point.vectors[..count].to_vec(),
                    squares: point.squares[..count].to_vec(),
                    matrix,
                }
            })
            .collect();
        Ok(Self {
            cutoff,
            points,
            target: self.target.clone(),
            ..*self
        })
    }

    /// Dimension of the largest matrix.
    #[must_use]
    pub fn largest(&self) -> usize {
        self.points
            .iter()
            .map(|point| point.vectors.len())
            .max()
            .unwrap_or(0)
    }
}

/// Whether a state takes part in transitions as a donor, an acceptor or both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Fill {
    Empty,
    Partial,
    Full,
}

fn fill(occupation: f64) -> Fill {
    if occupation.abs() <= OCCUPATION_TOLERANCE {
        Fill::Empty
    } else if (occupation - 1.0).abs() <= OCCUPATION_TOLERANCE {
        Fill::Full
    } else {
        Fill::Partial
    }
}

/// What an ordered pair of states contributes.
pub(crate) enum Pair {
    /// Not a forward transition.
    Absent,
    /// A forward transition inside the target group.
    Removed,
    /// A forward transition with this weight and gap; `scaled` when a
    /// projection onto the subspace reduced its weight.
    Kept { weight: f64, gap: f64, scaled: bool },
}

/// Whether a selection admits the Fermi surface of a set that carries its
/// occupation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Surface {
    /// Pairs of partially filled states and intraband terms, when the set
    /// carries its occupation function: the polarisation of a metal.
    Admitted,
    /// Never: the limit `q → 0` of the head, which for a metal is not
    /// computed.
    Refused,
}

/// Occupation classes and the target group of the bands in use.
pub(crate) struct Selection<'a> {
    bloch: &'a Bloch,
    fills: Vec<Vec<Fill>>,
    in_target: Vec<bool>,
    /// `p_nk`, the weight of every state in the subspace, for a projected
    /// polarisation; `None` for a target group.
    weights: Option<&'a [Vec<f64>]>,
    /// The occupation function, when the Fermi surface is admitted.
    smearing: Option<Smearing>,
}

/// The refusal of a partially filled state that the selection cannot treat.
fn metal_refusal(bloch: &Bloch, what: &str, surface: Surface) -> qemicore_common::QError {
    if bloch.smearing().is_some() && surface == Surface::Refused {
        unsupported(
            format!("the polarisation of a metal in the limit q → 0: {what}"),
            "the intraband term makes the head P_00(q) tend to a constant while 4π/q² diverges, so the k·p head of an insulator does not exist for a metal; its static (Thomas–Fermi) limit is taken from the q = 0 polarisation by crpa::run and crpa::screen_metal, and its limit at a complex frequency by head::response",
        )
    } else {
        unsupported(
            format!("the polarisation of a metal: {what}"),
            "the Fermi-surface term needs the occupation function, and these states carry none; attach it (Bloch::with_smearing), or put the partially filled band in the target group of a constrained polarisation",
        )
    }
}

impl<'a> Selection<'a> {
    /// Occupation classes of the lowest `bands` bands of `bloch` and the
    /// target group `target`, which [`check_target`] has accepted.
    ///
    /// Refuses occupations outside `[0, 1]`, and a partially filled band
    /// outside the target group unless the Fermi surface is admitted and the
    /// set carries its occupation function.
    pub(crate) fn new(
        bloch: &'a Bloch,
        bands: usize,
        target: &[usize],
        surface: Surface,
    ) -> Result<Self> {
        let smearing = match surface {
            Surface::Admitted => bloch.smearing(),
            Surface::Refused => None,
        };
        let mut in_target = vec![false; bands];
        for &band in target {
            in_target[band] = true;
        }
        let points = bloch.kpoints();
        let mut fills = Vec::with_capacity(points);
        for k in 0..points {
            let mut row = Vec::with_capacity(bands);
            for (band, &occupation) in bloch.occupations(k)[..bands].iter().enumerate() {
                if !(-OCCUPATION_TOLERANCE..=1.0 + OCCUPATION_TOLERANCE).contains(&occupation) {
                    return Err(unsupported(
                        format!(
                            "a polarisation from occupations outside [0, 1] (band {band} at mesh point {k}: {occupation})"
                        ),
                        "Methfessel–Paxton and cold smearing are not supported; use fixed filling, Fermi–Dirac or Gaussian smearing",
                    ));
                }
                let class = fill(occupation);
                if class == Fill::Partial && !in_target[band] && smearing.is_none() {
                    return Err(metal_refusal(
                        bloch,
                        &format!(
                            "band {band} is partially filled at mesh point {k} (occupation {occupation}) and is not in the target group"
                        ),
                        surface,
                    ));
                }
                row.push(class);
            }
            fills.push(row);
        }
        Ok(Self {
            bloch,
            fills,
            in_target,
            weights: None,
            smearing,
        })
    }

    /// Occupation classes of the lowest `bands` bands of `bloch` with the
    /// weights `p_nk` of the states in a subspace, which [`check_weights`]
    /// has accepted. Without an admitted Fermi surface a partially filled
    /// state must lie wholly in the subspace (`p ≥ 1 −`
    /// [`SUBSPACE_TOLERANCE`]).
    #[allow(clippy::needless_range_loop)] // Fills and weights share the (k, band) index.
    pub(crate) fn projected(
        bloch: &'a Bloch,
        bands: usize,
        weights: &'a [Vec<f64>],
        surface: Surface,
    ) -> Result<Self> {
        let everything: Vec<usize> = (0..bands).collect();
        let mut out = Self::new(bloch, bands, &everything, surface)?;
        if out.smearing.is_none() {
            for k in 0..bloch.kpoints() {
                for band in 0..bands {
                    if out.fills[k][band] == Fill::Partial
                        && weights[k][band] < 1.0 - SUBSPACE_TOLERANCE
                    {
                        return Err(metal_refusal(
                            bloch,
                            &format!(
                                "band {band} is partially filled at mesh point {k} (occupation {}) and lies only {} in the subspace",
                                bloch.occupations(k)[band],
                                weights[k][band]
                            ),
                            surface,
                        ));
                    }
                }
            }
        }
        out.in_target = vec![false; bands];
        out.weights = Some(weights);
        Ok(out)
    }

    /// What the pair from band `donor` at mesh point `k` to band `acceptor`
    /// at mesh point `other` contributes; refuses a transition across less
    /// than [`GAP_FLOOR`] without an admitted Fermi surface, and one whose
    /// occupations do not fall with its energy with it.
    pub(crate) fn pair(
        &self,
        k: usize,
        donor: usize,
        other: usize,
        acceptor: usize,
    ) -> Result<Pair> {
        let (from, to) = (self.fills[k][donor], self.fills[other][acceptor]);
        let (f_from, f_to) = (
            self.bloch.occupations(k)[donor],
            self.bloch.occupations(other)[acceptor],
        );
        let surface = self.smearing.is_some();
        let both_partial = from == Fill::Partial && to == Fill::Partial;
        // Two partial states of equal occupation: the first in (mesh point,
        // band) order is the donor, so that exactly one of the two ordered
        // pairs is forward.
        let forward = from > to
            || (both_partial
                && match f_from.total_cmp(&f_to) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => surface && (k, donor) < (other, acceptor),
                    std::cmp::Ordering::Less => false,
                });
        // A partial state with itself at q = 0: the intraband term.
        let intraband = surface && both_partial && k == other && donor == acceptor;
        if !forward && !intraband {
            return Ok(Pair::Absent);
        }
        if self.in_target[donor] && self.in_target[acceptor] {
            return Ok(Pair::Removed);
        }
        // Şaşıoğlu, Friedrich and Blügel: the transition lies in the
        // subspace with probability p_nk p_mk', and P_d holds that share.
        let mut factor = 1.0;
        let mut scaled = false;
        if let Some(weights) = self.weights {
            let (p_from, p_to) = (weights[k][donor], weights[other][acceptor]);
            if p_from >= 1.0 - SUBSPACE_TOLERANCE && p_to >= 1.0 - SUBSPACE_TOLERANCE {
                return Ok(Pair::Removed);
            }
            factor = 1.0 - p_from * p_to;
            scaled = p_from * p_to != 0.0;
        }
        let (e_from, e_to) = (
            self.bloch.eigenvalues(k)[donor],
            self.bloch.eigenvalues(other)[acceptor],
        );
        let gap = e_to - e_from;
        if let Some(smearing) = self.smearing {
            let weight = if intraband {
                // Its own reverse: half here, half from the reverse identity.
                0.5 * smearing.derivative(e_from) * factor
            } else if gap.abs() < DEGENERATE_FRACTION * smearing.width() {
                smearing.derivative(0.5 * (e_from + e_to)) * factor
            } else if gap > 0.0 {
                -(f_from - f_to) / gap * factor
            } else {
                return Err(numeric(
                    "qemicore_wannier::polarisation",
                    format!(
                        "band {donor} at mesh point {k} is more occupied than band {acceptor} at mesh point {other} but lies {:e} Ha above it: the occupations do not fall with the energy",
                        -gap
                    ),
                ));
            };
            return Ok(Pair::Kept {
                weight,
                gap,
                scaled,
            });
        }
        if gap.is_nan() || gap < GAP_FLOOR {
            return Err(unsupported(
                format!(
                    "the polarisation of a metal: band {donor} at mesh point {k} is more occupied than band {acceptor} at mesh point {other}, {gap:e} Ha above it"
                ),
                "every transition must cross a gap of at least 1e-6 Ha without an occupation function; bands that overlap in energy at fixed filling, or a Fermi surface outside the target group of states that carry no occupation function, are not supported",
            ));
        }
        Ok(Pair::Kept {
            weight: -(f_from - f_to) / gap * factor,
            gap,
            scaled,
        })
    }
}

/// `(s, t)` of a forward pair across `gap` at the imaginary frequency
/// `omega`: `Δ/(Δ − iω) = s + i t` (see the module docs), exactly `(1, 0)` at
/// `ω = 0`.
pub(crate) fn frequency_factors(gap: f64, omega: f64) -> (f64, f64) {
    if omega == 0.0 {
        (1.0, 0.0)
    } else {
        let square = gap * gap;
        let denominator = square + omega * omega;
        (square / denominator, omega * gap / denominator)
    }
}

/// The four real coefficients `[e_r, e_i, o_r, o_i]` of a forward pair across
/// `gap` at the complex frequency `z` of `omega` on `axis`: with the forward
/// factor `a = Δ/(Δ − z)` and the reverse factor `b = Δ/(Δ + z)`, the even
/// part `e = (a + b)/2 = Δ²/(Δ² − z²)` and the odd part
/// `o = (a − b)/2 = Δz/(Δ² − z²)` (see the module docs). On the imaginary
/// axis this is `[s, 0, 0, t]` of [`frequency_factors`], bit for bit. A pair
/// across a gap of zero carries nothing at any `z ≠ 0`.
pub(crate) fn pair_factors(gap: f64, omega: f64, axis: Axis) -> [f64; 4] {
    match axis {
        Axis::Imaginary => {
            let (even, odd) = frequency_factors(gap, omega);
            [even, 0.0, 0.0, odd]
        }
        Axis::Real { broadening } => {
            if gap == 0.0 {
                return [0.0; 4];
            }
            // z = ω + iη, z² = (ω² − η²) + 2iωη, d = Δ² − z².
            let square = gap * gap;
            let (real, imaginary) = (
                square - (omega * omega - broadening * broadening),
                -2.0 * omega * broadening,
            );
            let norm = real * real + imaginary * imaginary;
            // 1/d = conj(d)/|d|².
            let (inverse_re, inverse_im) = (real / norm, -imaginary / norm);
            // o = Δ z / d with z = ω + iη.
            let (z_re, z_im) = (gap * omega, gap * broadening);
            [
                square * inverse_re,
                square * inverse_im,
                z_re * inverse_re - z_im * inverse_im,
                z_re * inverse_im + z_im * inverse_re,
            ]
        }
    }
}

/// `[1, 0, 0, 0]` for a Fermi-surface pair (across less than
/// `plan.surface`) at `ω = 0` on the real axis: its static weight, the
/// `ω → 0` value of the number-conserving relaxation form (see the module
/// docs, *Complex frequencies*); `None` for every other pair and point.
fn static_surface(gap: f64, omega: f64, plan: &Passes<'_>) -> Option<[f64; 4]> {
    let real = matches!(plan.axis, Axis::Real { .. });
    (real && omega == 0.0 && gap.abs() < plan.surface).then_some([1.0, 0.0, 0.0, 0.0])
}

/// Refuse frequencies that are not finite, non-negative and strictly
/// ascending, none, or more than [`MAX_FREQUENCIES`].
pub(crate) fn check_frequencies(frequencies: &[f64]) -> Result<()> {
    let ordered = frequencies.windows(2).all(|pair| pair[0] < pair[1]);
    if frequencies.is_empty()
        || frequencies.len() > MAX_FREQUENCIES
        || !ordered
        || frequencies.iter().any(|w| !(w.is_finite() && *w >= 0.0))
    {
        return Err(invalid(
            "wannier.polarisation.frequencies",
            format!(
                "frequencies {frequencies:?} must be between one and {MAX_FREQUENCIES} finite, non-negative values in Hartree, strictly ascending"
            ),
        ));
    }
    Ok(())
}

/// Refuse a broadening on the real axis that is not positive and finite.
pub(crate) fn check_axis(axis: Axis) -> Result<()> {
    match axis {
        Axis::Imaginary => Ok(()),
        Axis::Real { broadening } if broadening.is_finite() && broadening > 0.0 => Ok(()),
        Axis::Real { broadening } => Err(invalid(
            "wannier.polarisation.broadening",
            format!(
                "the broadening η = {broadening} Ha of the real frequency axis must be positive and finite: the retarded response is evaluated at ω + iη, never on the axis itself"
            ),
        )),
    }
}

/// The plane waves `q + G` of mesh point `q` of `bloch` with
/// `|q+G|²/2 ≤ cutoff`.
///
/// # Errors
/// Refuses a mesh point outside the mesh, a cutoff that is not positive and
/// finite, and a cutoff that holds more than [`MAX_PLANE_WAVES`] plane waves.
pub fn sphere(bloch: &Bloch, q: usize, cutoff: f64) -> Result<Sphere> {
    if !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(invalid(
            "wannier.polarisation.cutoff",
            format!("the dielectric cutoff {cutoff} Ha must be positive and finite"),
        ));
    }
    if q >= bloch.kpoints() {
        return Err(invalid(
            "wannier.polarisation.q",
            format!(
                "mesh point {q} is outside the {} of the mesh",
                bloch.kpoints()
            ),
        ));
    }
    let over = || {
        unsupported(
            format!(
                "a dielectric matrix of more than {MAX_PLANE_WAVES} plane waves at mesh point {q} (cutoff {cutoff} Ha)"
            ),
            "the dense factorisation is limited to 2048 plane waves per mesh point; lower the dielectric cutoff",
        )
    };
    let mesh = bloch.mesh();
    let cell = bloch.cell();
    let direct = cell.direct();
    let coordinates = mesh_coordinates(mesh, q);
    let radius = (2.0 * cutoff).sqrt();
    // |frac_a| = |Q·a_a|/2π ≤ |Q||a_a|/2π for the fractional components of Q.
    let mut reach = [0_i64; 3];
    let mut searched: u64 = 1;
    for axis in 0..3 {
        let bound = radius * dot3(direct[axis], direct[axis]).sqrt() / std::f64::consts::TAU;
        if bound.is_nan() || bound > 1e6 {
            return Err(over());
        }
        #[allow(clippy::cast_possible_truncation)] // Bounded just above.
        {
            reach[axis] = bound.ceil() as i64 + 1;
        }
        searched = searched.saturating_mul(2 * reach[axis].unsigned_abs() + 1);
    }
    if searched > SEARCH_LIMIT {
        return Err(over());
    }
    let mut found: Vec<([i32; 3], f64)> = Vec::new();
    for g0 in -reach[0]..=reach[0] {
        for g1 in -reach[1]..=reach[1] {
            for g2 in -reach[2]..=reach[2] {
                let g = [g0, g1, g2];
                // One division per component, so that −(q+G) is the exact
                // negative and has exactly the same length.
                let fraction: [f64; 3] = std::array::from_fn(|a| {
                    let size = i64::try_from(mesh[a]).unwrap_or(1);
                    let frequency = i64::try_from(coordinates[a]).unwrap_or(0) + size * g[a];
                    frequency as f64 / size as f64
                });
                let vector = cell.reciprocal(fraction);
                let square = dot3(vector, vector);
                if 0.5 * square <= cutoff {
                    found.push((g.map(|x| i32::try_from(x).unwrap_or(0)), square));
                }
            }
        }
    }
    if found.len() > MAX_PLANE_WAVES {
        return Err(over());
    }
    found.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    Ok(Sphere {
        vectors: found.iter().map(|entry| entry.0).collect(),
        squares: found.iter().map(|entry| entry.1).collect(),
    })
}

/// Refuse weights `p_nk` that are not one finite number in `[0, 1]` (to
/// [`SUBSPACE_TOLERANCE`]) per state of the lowest `bands` bands at every
/// mesh point.
pub(crate) fn check_weights(bloch: &Bloch, bands: usize, weights: &[Vec<f64>]) -> Result<()> {
    let shaped = weights.len() == bloch.kpoints()
        && weights.iter().all(|row| {
            row.len() >= bands
                && row[..bands].iter().all(|p| {
                    p.is_finite() && (-SUBSPACE_TOLERANCE..=1.0 + SUBSPACE_TOLERANCE).contains(p)
                })
        });
    if shaped {
        Ok(())
    } else {
        Err(invalid(
            "wannier.polarisation.weights",
            format!(
                "the weights in the subspace need one number in [0, 1] per band of the first {bands} at each of the {} mesh points",
                bloch.kpoints()
            ),
        ))
    }
}

/// Refuse a target group that is not strictly ascending or names a band at
/// or beyond `bands`.
pub(crate) fn check_target(target: &[usize], bands: usize) -> Result<()> {
    if target.windows(2).any(|pair| pair[0] >= pair[1])
        || target.last().is_some_and(|&last| last >= bands)
    {
        return Err(invalid(
            "wannier.polarisation.target",
            format!(
                "the target group {target:?} must be strictly ascending band indices below {bands}"
            ),
        ));
    }
    Ok(())
}

/// Index on the cell grid of integer vector `n`.
pub(crate) fn grid_index(grid: [usize; 3], n: [i32; 3]) -> usize {
    let mut index = 0;
    for axis in 0..3 {
        let size = i64::try_from(grid[axis]).unwrap_or(1);
        index =
            index * grid[axis] + usize::try_from(i64::from(n[axis]).rem_euclid(size)).unwrap_or(0);
    }
    index
}

fn cell_plan(bloch: &Bloch) -> Result<Plan> {
    Plan::new(bloch.grid()).map_err(|_| {
        unsupported(
            format!("a polarisation on a cell grid of {:?} points", bloch.grid()),
            "the transform needs axis lengths with prime factors 2, 3 and 5 only",
        )
    })
}

/// `u_nk(r_j) = Σ_G c_G exp(i G·r_j)` on the cell grid.
fn periodic_part(
    ctx: &Ctx,
    bloch: &Bloch,
    plan: &Plan,
    k: usize,
    band: usize,
) -> Result<Vec<Complex>> {
    let grid = bloch.grid();
    let mut field = vec![[0.0, 0.0]; plan.point_count()];
    for (mode, coefficient) in bloch.modes(k).iter().zip(bloch.coefficients(k, band)) {
        field[grid_index(grid, *mode)] = coefficient.to_pair();
    }
    let transformed = plan.transform(ctx, &field, Direction::Inverse)?;
    // The inverse transform divides by the point count; undo that.
    let scale = plan.point_count() as f64;
    Ok(transformed
        .values()
        .iter()
        .map(|z| Complex::from_pair(*z).scale(scale))
        .collect())
}

/// Refuse a basis the cell grid cannot resolve without aliasing: the span of
/// the plane waves of a state plus the largest `G + G₀` read must stay below
/// the grid length on every axis.
fn resolvable(bloch: &Bloch, spheres: &[Sphere]) -> Result<()> {
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    for axis in 0..3 {
        let (mut low, mut high) = (i64::MAX, i64::MIN);
        for k in 0..bloch.kpoints() {
            for mode in bloch.modes(k) {
                low = low.min(i64::from(mode[axis]));
                high = high.max(i64::from(mode[axis]));
            }
        }
        let span = if high >= low { high - low } else { 0 };
        let mut read: i64 = 0;
        for (q, sphere) in spheres.iter().enumerate() {
            // k + q folds back by one reciprocal vector on this axis for some
            // k exactly when q has a nonzero component there.
            let folds = i64::from(mesh_coordinates(mesh, q)[axis] > 0);
            for g in &sphere.vectors {
                let g = i64::from(g[axis]);
                read = read.max(g.abs()).max((g + folds).abs());
            }
        }
        if span + read >= i64::try_from(grid[axis]).unwrap_or(0) {
            return Err(unsupported(
                format!(
                    "a dielectric cutoff whose plane waves the cell grid cannot resolve (axis {axis}: {} grid points, states span {span}, largest vector read {read})",
                    grid[axis]
                ),
                "products of two states must be held without aliasing; lower the dielectric cutoff or use a finer cell grid, as the plane-wave engine's density grid is",
            ));
        }
    }
    Ok(())
}

/// `M^{nm}_G(k,q) = ⟨ψ_nk|exp(−i(q+G)·r)|ψ_m,k+q⟩` for band `n` at mesh point
/// `k`, band `m` at `k + q` and every `G` of `vectors`, by a transform of the
/// product of the two periodic parts on the cell grid.
///
/// # Errors
/// Refuses indices outside the Bloch set, a cell grid without a transform and
/// vectors the grid cannot resolve; propagates memory exhaustion and
/// cancellation.
pub fn matrix_elements(
    ctx: &Ctx,
    bloch: &Bloch,
    (k, n): (usize, usize),
    (q, m): (usize, usize),
    vectors: &[[i32; 3]],
) -> Result<Vec<Complex>> {
    ctx.check_cancelled()?;
    if k >= bloch.kpoints() || q >= bloch.kpoints() || n >= bloch.bands() || m >= bloch.bands() {
        return Err(invalid(
            "wannier.polarisation",
            "a matrix element names a mesh point or band outside the Bloch set",
        ));
    }
    let squares = vec![0.0; vectors.len()];
    let mut spheres = vec![
        Sphere {
            vectors: Vec::new(),
            squares: Vec::new(),
        };
        bloch.kpoints()
    ];
    spheres[q] = Sphere {
        vectors: vectors.to_vec(),
        squares,
    };
    resolvable(bloch, &spheres)?;
    let plan = cell_plan(bloch)?;
    let mesh = bloch.mesh();
    let steps = mesh_coordinates(mesh, q).map(|c| i32::try_from(c).unwrap_or(0));
    let (other, shift) = neighbour(mesh, k, steps);
    let left = periodic_part(ctx, bloch, &plan, k, n)?;
    let right = periodic_part(ctx, bloch, &plan, other, m)?;
    let product: Vec<[f64; 2]> = left
        .iter()
        .zip(&right)
        .map(|(a, b)| (a.conj() * *b).to_pair())
        .collect();
    let transformed = plan.transform(ctx, &product, Direction::Forward)?;
    let scale = 1.0 / plan.point_count() as f64;
    Ok(vectors
        .iter()
        .map(|g| {
            let moved = [g[0] + shift[0], g[1] + shift[1], g[2] + shift[2]];
            Complex::from_pair(transformed.values()[grid_index(bloch.grid(), moved)]).scale(scale)
        })
        .collect())
}

/// Marks a grid slot that holds no plane wave of a mesh point.
pub(crate) const NO_MODE: u32 = u32::MAX;

/// What the matrix elements are computed from.
enum Source {
    /// Periodic parts `parts[k][band]` on the cell grid and its transform.
    Transform {
        parts: Vec<Vec<Vec<Complex>>>,
        plan: Plan,
    },
    /// `tables[k][slot]`: position among the plane waves of mesh point `k` of
    /// the one stored at that slot of the cell grid, or [`NO_MODE`].
    Coefficients { tables: Vec<Vec<u32>> },
}

/// For every plane wave of mesh point `k`, where `mode + moved` sits among
/// the plane waves of mesh point `other`; `None` when it is not one of them.
pub(crate) fn partners(
    bloch: &Bloch,
    table: &[u32],
    k: usize,
    moved: [i32; 3],
) -> Vec<Option<usize>> {
    let grid = bloch.grid();
    bloch
        .modes(k)
        .iter()
        .map(|mode| {
            let target = [mode[0] + moved[0], mode[1] + moved[1], mode[2] + moved[2]];
            // A vector on or beyond the Nyquist planes would wrap onto the
            // slot of another plane wave.
            let inside = (0..3).all(|a| 2 * (target[a].unsigned_abs() as usize) < grid[a].max(1));
            if !inside {
                return None;
            }
            let slot = table[grid_index(grid, target)];
            (slot != NO_MODE).then_some(slot as usize)
        })
        .collect()
}

/// What one pass sums: the stages of band counts, the frequencies and their
/// axis, and which of the four parts `[e_r, e_i, o_r, o_i]` of
/// [`pair_factors`] are accumulated (`e_r` always).
struct Passes<'a> {
    stage_of: &'a [usize],
    stages: usize,
    frequencies: &'a [f64],
    axis: Axis,
    parts: [bool; 4],
    /// The gap below which a pair is a Fermi-surface pair:
    /// [`DEGENERATE_FRACTION`] of the smearing width when the Fermi surface
    /// is admitted, zero otherwise (no pair is then below it).
    surface: f64,
}

impl Passes<'_> {
    /// The parts accumulated, in order: the slot of part `kept[r]` at
    /// frequency `f` is `r · frequencies + f`.
    fn kept(&self) -> Vec<usize> {
        (0..4).filter(|&part| self.parts[part]).collect()
    }

    /// Number of lower triangles per stage: one per frequency and part kept.
    fn slots(&self) -> usize {
        self.frequencies.len() * self.kept().len()
    }
}

/// `target += weight · element element†` on the lower triangle.
fn accumulate(target: &mut [Complex], element: &[Complex], weight: f64) {
    let size = element.len();
    for column in 0..size {
        let right = element[column].conj().scale(weight);
        for row in column..size {
            target[column * size + row] += element[row] * right;
        }
    }
}

/// The forward part of the polarisation at mesh point `q`: per stage of band
/// counts, one lower triangle (column-major, `rows ≥ column`) per slot of
/// [`Passes::slots`] — the even part at each frequency, then the odd part at
/// each — each holding the transitions whose higher band falls in that stage.
/// Without the prefactor.
fn forward(
    ctx: &Ctx,
    bloch: &Bloch,
    selection: &Selection<'_>,
    source: &Source,
    plan: &Passes<'_>,
    q: usize,
    sphere: &Sphere,
) -> Result<Vec<Vec<Vec<Complex>>>> {
    let size = sphere.vectors.len();
    let bands = plan.stage_of.len();
    let count = plan.frequencies.len();
    let kept = plan.kept();
    let (mesh, grid) = (bloch.mesh(), bloch.grid());
    let steps = mesh_coordinates(mesh, q).map(|c| i32::try_from(c).unwrap_or(0));
    let mut out = vec![vec![vec![Complex::ZERO; size * size]; plan.slots()]; plan.stages];
    let mut element = vec![Complex::ZERO; size];
    let mut product = match source {
        Source::Transform { plan, .. } => vec![[0.0, 0.0]; plan.point_count()],
        Source::Coefficients { .. } => Vec::new(),
    };
    for k in 0..bloch.kpoints() {
        ctx.check_cancelled()?;
        let (other, shift) = neighbour(mesh, k, steps);
        let moved = |g: &[i32; 3]| [g[0] + shift[0], g[1] + shift[1], g[2] + shift[2]];
        // Where each element is read: a grid slot, or a list of partners.
        let read: Vec<usize> = match source {
            Source::Transform { .. } => sphere
                .vectors
                .iter()
                .map(|g| grid_index(grid, moved(g)))
                .collect(),
            Source::Coefficients { .. } => Vec::new(),
        };
        let partner: Vec<Vec<Option<usize>>> = match source {
            Source::Transform { .. } => Vec::new(),
            Source::Coefficients { tables } => sphere
                .vectors
                .iter()
                .map(|g| partners(bloch, &tables[other], k, moved(g)))
                .collect(),
        };
        for donor in 0..bands {
            for acceptor in 0..bands {
                let Pair::Kept { weight, gap, .. } = selection.pair(k, donor, other, acceptor)?
                else {
                    continue;
                };
                match source {
                    Source::Transform { parts, plan } => {
                        for (slot, (a, b)) in product
                            .iter_mut()
                            .zip(parts[k][donor].iter().zip(&parts[other][acceptor]))
                        {
                            *slot = (a.conj() * *b).to_pair();
                        }
                        let transformed = plan.transform(ctx, &product, Direction::Forward)?;
                        let values = transformed.values();
                        let scale = 1.0 / plan.point_count() as f64;
                        for (slot, &index) in element.iter_mut().zip(&read) {
                            *slot = Complex::from_pair(values[index]).scale(scale);
                        }
                    }
                    Source::Coefficients { .. } => {
                        let left = bloch.coefficients(k, donor);
                        let right = bloch.coefficients(other, acceptor);
                        for (slot, list) in element.iter_mut().zip(&partner) {
                            let mut total = Complex::ZERO;
                            for (a, index) in left.iter().zip(list) {
                                if let Some(index) = *index {
                                    total += a.conj() * right[index];
                                }
                            }
                            *slot = total;
                        }
                    }
                }
                let target = &mut out[plan.stage_of[donor.max(acceptor)]];
                for (slot, &omega) in plan.frequencies.iter().enumerate() {
                    // At ω = 0 on the imaginary axis the factor is exactly
                    // one: the static sum.
                    let factors = static_surface(gap, omega, plan)
                        .unwrap_or_else(|| pair_factors(gap, omega, plan.axis));
                    for (rank, &part) in kept.iter().enumerate() {
                        if factors[part] != 0.0 {
                            accumulate(
                                &mut target[rank * count + slot],
                                &element,
                                weight * factors[part],
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Element `(row, column)` of a Hermitian matrix stored by its lower triangle.
fn hermitian_element(lower: &[Complex], size: usize, row: usize, column: usize) -> Complex {
    if row >= column {
        lower[column * size + row]
    } else {
        lower[row * size + column].conj()
    }
}

/// The polarisation at one imaginary frequency (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct Imaginary {
    /// `ω` in Hartree.
    pub frequency: f64,
    /// The even part `H` of `P(q, iω)` on every mesh point: Hermitian,
    /// negative semidefinite, and at `ω = 0` the static polarisation bit for
    /// bit. Its counts are those of the static sum.
    pub polarisation: Polarisation,
    /// Largest modulus of an element of the odd part `D`, over every mesh
    /// point, relative to the largest modulus of an element of the two
    /// halves `F^t(q)` and `[F^t_{−G,−G'}(−q)]*` it is the difference of: the
    /// relative departure of the states from time-reversal symmetry, which
    /// does not grow with `ω` as a ratio to `H` would. Zero for states with
    /// that symmetry up to rounding, and exactly zero at `ω = 0`.
    pub odd: f64,
}

/// Compute the static polarisation of the lowest `controls.bands` bands of
/// `bloch` on every mesh point, with the transitions inside
/// `controls.target` removed.
///
/// # Errors
/// As [`ladder`].
pub fn run(ctx: &Ctx, bloch: &Bloch, controls: &Controls) -> Result<Polarisation> {
    let mut all = ladder(ctx, bloch, controls, &[controls.bands])?;
    all.pop().ok_or_else(|| {
        numeric(
            "qemicore_wannier::polarisation::run",
            "no polarisation was produced",
        )
    })
}

/// The polarisation for each of several band counts in one pass:
/// `band_counts` is strictly ascending and ends at `controls.bands`, and
/// entry `s` of the result is what [`run`] returns with `band_counts[s]`
/// bands.
///
/// # Errors
/// Refuses band counts that are empty, not ascending, zero, beyond the Bloch
/// set or not ending at `controls.bands`; a target group that is not strictly
/// ascending or names a band outside those in use; a cutoff that is not
/// positive and finite, holds more than [`MAX_PLANE_WAVES`] plane waves at a
/// mesh point, or reaches plane waves the cell grid cannot resolve;
/// occupations outside `[0, 1]`; for states without an occupation function,
/// a partially filled band outside the target group and any transition with
/// a gap below [`GAP_FLOOR`] (a metal), and for states with one, occupations
/// that do not fall with the energy; and a band count with no transition at
/// all between an occupied and an empty state. Propagates memory exhaustion
/// and cancellation.
pub fn ladder(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &Controls,
    band_counts: &[usize],
) -> Result<Vec<Polarisation>> {
    let summed = ladder_with(
        ctx,
        bloch,
        controls,
        band_counts,
        None,
        (&[0.0], Axis::Imaginary),
        false,
    )?;
    Ok(summed.statics())
}

/// The polarisations of [`ladder`] with the share of every transition that
/// lies in a subspace removed instead of the transitions of a target group:
/// the projected constrained polarisation of Şaşıoğlu, Friedrich and Blügel
/// for an entangled subspace (see the module docs). `weights[k][n]` is
/// `p_nk`, the weight of band `n` at mesh point `k` in the subspace, and
/// `controls.target` must be empty. Returned with them, per band count, the
/// number of transitions whose weight was reduced but not removed.
///
/// For weights that are exactly zero or wholly one (to
/// [`SUBSPACE_TOLERANCE`]) — an isolated band group — the result is what
/// [`ladder`] returns with that group as the target, bit for bit.
///
/// # Errors
/// As [`ladder`]; refuses a non-empty target, weights of the wrong shape or
/// outside `[0, 1]`, and, for states without an occupation function, a
/// partially filled state that does not lie wholly in the subspace.
pub fn ladder_projected(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &Controls,
    band_counts: &[usize],
    weights: &[Vec<f64>],
) -> Result<(Vec<Polarisation>, Vec<usize>)> {
    check_no_target(controls)?;
    let summed = ladder_with(
        ctx,
        bloch,
        controls,
        band_counts,
        Some(weights),
        (&[0.0], Axis::Imaginary),
        false,
    )?;
    let reduced = summed.reduced.clone();
    Ok((summed.statics(), reduced))
}

/// The polarisation of [`run`] at each of the imaginary frequencies
/// `frequencies` (Hartree, non-negative, strictly ascending): its even part
/// and the measured size of its odd part (see the module docs). The entry at
/// `ω = 0` is what [`run`] returns, bit for bit.
///
/// # Errors
/// As [`ladder`]; refuses frequencies that are not finite, non-negative and
/// strictly ascending, and more than [`MAX_FREQUENCIES`] of them.
pub fn imaginary(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &Controls,
    frequencies: &[f64],
) -> Result<Vec<Imaginary>> {
    check_frequencies(frequencies)?;
    let summed = ladder_with(
        ctx,
        bloch,
        controls,
        &[controls.bands],
        None,
        (frequencies, Axis::Imaginary),
        false,
    )?;
    Ok(summed.imaginary(frequencies))
}

/// The projected polarisation of [`ladder_projected`], at one band count, at
/// each of the imaginary frequencies `frequencies`, with the number of
/// transitions whose weight was reduced but not removed.
///
/// # Errors
/// As [`ladder_projected`] and [`imaginary`].
pub fn imaginary_projected(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &Controls,
    frequencies: &[f64],
    weights: &[Vec<f64>],
) -> Result<(Vec<Imaginary>, usize)> {
    check_no_target(controls)?;
    check_frequencies(frequencies)?;
    let summed = ladder_with(
        ctx,
        bloch,
        controls,
        &[controls.bands],
        Some(weights),
        (frequencies, Axis::Imaginary),
        false,
    )?;
    let reduced = summed.reduced.last().copied().unwrap_or(0);
    Ok((summed.imaginary(frequencies), reduced))
}

/// The polarisation of [`run`] — or, with `weights`, the projected one of
/// [`ladder_projected`] — at each of the `frequencies` (Hartree,
/// non-negative, strictly ascending) on `axis`, **with its odd part kept**:
/// `P(q, z) = H(e_r) + i H(e_i) + D(o_r) + i D(o_i)` as general complex
/// matrices, assuming nothing of the states (see the module docs, *Complex
/// frequencies*). Returned with the number of transitions whose weight a
/// projection reduced but did not remove.
///
/// On the imaginary axis the even part of each entry is what [`imaginary`]
/// returns, and the entry at `ω = 0` is what [`run`] returns, bit for bit;
/// on the real axis the entry at `ω = 0` is the imaginary axis at `iη`,
/// except that Fermi-surface pairs carry their static weight there (see the
/// module docs, *Complex frequencies*).
///
/// # Errors
/// As [`ladder`] and [`ladder_projected`]; refuses frequencies that are not
/// finite, non-negative and strictly ascending, more than
/// [`MAX_FREQUENCIES`] of them, and a broadening that is not positive and
/// finite.
pub fn response(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &Controls,
    axis: Axis,
    frequencies: &[f64],
    weights: Option<&[Vec<f64>]>,
) -> Result<(Vec<Response>, usize)> {
    if weights.is_some() {
        check_no_target(controls)?;
    }
    check_frequencies(frequencies)?;
    check_axis(axis)?;
    let mut summed = ladder_with(
        ctx,
        bloch,
        controls,
        &[controls.bands],
        weights,
        (frequencies, axis),
        true,
    )?;
    let reduced = summed.reduced.last().copied().unwrap_or(0);
    let odd = summed.odd.pop().unwrap_or_default();
    let complete = summed.complete.pop().unwrap_or_default();
    Ok((
        complete
            .into_iter()
            .zip(odd)
            .zip(frequencies)
            .map(|((polarisation, odd), &frequency)| Response {
                frequency,
                axis,
                polarisation,
                odd,
            })
            .collect(),
        reduced,
    ))
}

fn check_no_target(controls: &Controls) -> Result<()> {
    if controls.target.is_empty() {
        Ok(())
    } else {
        Err(invalid(
            "wannier.polarisation.target",
            "a projected polarisation takes weights in the subspace, not a target group",
        ))
    }
}

/// What one pass returns: per stage, per frequency, the real even part
/// `H(e_r)`, the whole complex matrix when it was asked for, and the
/// relative size of the odd part; per stage, the reduced transitions.
struct Summed {
    polarisations: Vec<Vec<Polarisation>>,
    complete: Vec<Vec<Polarisation>>,
    odd: Vec<Vec<f64>>,
    reduced: Vec<usize>,
}

impl Summed {
    /// The first frequency of every stage: the static polarisations.
    fn statics(self) -> Vec<Polarisation> {
        self.polarisations
            .into_iter()
            .filter_map(|stage| stage.into_iter().next())
            .collect()
    }

    /// Every frequency of the last stage.
    fn imaginary(mut self, frequencies: &[f64]) -> Vec<Imaginary> {
        let odd = self.odd.pop().unwrap_or_default();
        let last = self.polarisations.pop().unwrap_or_default();
        last.into_iter()
            .zip(odd)
            .zip(frequencies)
            .map(|((polarisation, odd), &frequency)| Imaginary {
                frequency,
                polarisation,
                odd,
            })
            .collect()
    }
}

#[allow(clippy::too_many_lines)] // Refusals, the count of transitions, the sum, then the reverse pairs, in order.
fn ladder_with(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &Controls,
    band_counts: &[usize],
    weights: Option<&[Vec<f64>]>,
    (frequencies, axis): (&[f64], Axis),
    complete: bool,
) -> Result<Summed> {
    ctx.check_cancelled()?;
    let ascending = band_counts.windows(2).all(|pair| pair[0] < pair[1]);
    let bands = controls.bands;
    if band_counts.first().is_none_or(|&first| first == 0)
        || !ascending
        || band_counts.last() != Some(&bands)
        || bands > bloch.bands()
    {
        return Err(invalid(
            "wannier.polarisation.bands",
            format!(
                "band counts {band_counts:?} must be positive, strictly ascending, end at the requested {bands} and stay within the {} bands of the Bloch set",
                bloch.bands()
            ),
        ));
    }
    check_target(&controls.target, bands)?;
    if let Some(weights) = weights {
        check_weights(bloch, bands, weights)?;
    }
    let points = bloch.kpoints();
    let mesh = bloch.mesh();
    let spheres: Vec<Sphere> = (0..points)
        .map(|q| sphere(bloch, q, controls.cutoff))
        .collect::<Result<_>>()?;
    let plan = cell_plan(bloch)?;

    let selection = match weights {
        Some(weights) => Selection::projected(bloch, bands, weights, Surface::Admitted)?,
        None => Selection::new(bloch, bands, &controls.target, Surface::Admitted)?,
    };
    // The bands a projected sum names: those with any weight in the subspace.
    let named: Vec<usize> = match weights {
        Some(weights) => (0..bands)
            .filter(|&band| weights.iter().any(|row| row[band] > 0.0))
            .collect(),
        None => controls.target.clone(),
    };
    let stages = band_counts.len();
    let stage_of: Vec<usize> = (0..bands)
        .map(|band| {
            band_counts
                .iter()
                .position(|&count| band < count)
                .unwrap_or(0)
        })
        .collect();

    // Every transition is examined once before any is summed, so that a
    // refusal does not depend on which mesh point a thread reaches first.
    let mut kept = vec![0_usize; stages];
    let mut removed = vec![0_usize; stages];
    let mut reduced = vec![0_usize; stages];
    let mut smallest = vec![f64::INFINITY; stages];
    for q in 0..points {
        ctx.check_cancelled()?;
        let steps = mesh_coordinates(mesh, q).map(|c| i32::try_from(c).unwrap_or(0));
        for k in 0..points {
            let (other, _) = neighbour(mesh, k, steps);
            for donor in 0..bands {
                for acceptor in 0..bands {
                    let stage = stage_of[donor.max(acceptor)];
                    match selection.pair(k, donor, other, acceptor)? {
                        Pair::Absent => {}
                        Pair::Removed => removed[stage] += 1,
                        Pair::Kept { gap, scaled, .. } => {
                            kept[stage] += 1;
                            reduced[stage] += usize::from(scaled);
                            smallest[stage] = smallest[stage].min(gap);
                        }
                    }
                }
            }
        }
    }
    for stage in 1..stages {
        kept[stage] += kept[stage - 1];
        removed[stage] += removed[stage - 1];
        reduced[stage] += reduced[stage - 1];
        smallest[stage] = smallest[stage].min(smallest[stage - 1]);
    }
    if let Some(stage) = (0..stages).find(|&s| kept[s] + removed[s] == 0) {
        return Err(invalid(
            "wannier.polarisation.bands",
            format!(
                "the first {} bands hold no transition between an occupied and an empty state: too few empty bands were computed",
                band_counts[stage]
            ),
        ));
    }

    let passes = Passes {
        stage_of: &stage_of,
        stages,
        frequencies,
        axis,
        parts: match axis {
            Axis::Imaginary => [
                true,
                false,
                false,
                frequencies.iter().any(|&omega| omega != 0.0),
            ],
            Axis::Real { .. } => [true; 4],
        },
        surface: bloch
            .smearing()
            .map_or(0.0, |smearing| DEGENERATE_FRACTION * smearing.width()),
    };
    let slots = passes.slots() as u64;
    let grid_points = plan.point_count() as u64;
    let largest_sphere = spheres.iter().map(|s| s.vectors.len()).max().unwrap_or(0) as u64;
    let largest_basis = (0..points).map(|k| bloch.modes(k).len()).max().unwrap_or(0) as u64;
    let by_coefficients = match controls.elements {
        Elements::Coefficients => true,
        Elements::Transform => false,
        // The cheaper of the two, and never the transform where the cell
        // grid cannot hold what it would read.
        Elements::Automatic => {
            (largest_sphere.saturating_mul(largest_basis)) as f64
                <= grid_points as f64 * (grid_points as f64).log2()
                || resolvable(bloch, &spheres).is_err()
        }
    };
    let mut matrices: u64 = 0;
    for sphere in &spheres {
        let size = sphere.vectors.len() as u64;
        matrices = matrices.saturating_add(
            (size * size * 16 * stages as u64)
                .saturating_mul(slots)
                .saturating_mul(2),
        );
    }
    let threads = rayon::current_num_threads() as u64;
    let working = if by_coefficients {
        (points as u64 * grid_points * 4)
            .saturating_add(threads * largest_sphere * largest_basis * 16)
    } else {
        (points as u64)
            .saturating_mul(bands as u64)
            .saturating_mul(grid_points * 16)
            .saturating_add(threads * grid_points * 48)
    };
    ctx.memory().check(working.saturating_add(matrices))?;

    let source = if by_coefficients {
        let grid = bloch.grid();
        let tables = (0..points)
            .map(|k| {
                let mut table = vec![NO_MODE; plan.point_count()];
                for (position, mode) in bloch.modes(k).iter().enumerate() {
                    table[grid_index(grid, *mode)] = u32::try_from(position).unwrap_or(NO_MODE);
                }
                table
            })
            .collect();
        Source::Coefficients { tables }
    } else {
        resolvable(bloch, &spheres)?;
        let parts = (0..points)
            .into_par_iter()
            .map(|k| {
                (0..bands)
                    .map(|band| periodic_part(ctx, bloch, &plan, k, band))
                    .collect::<Result<_>>()
            })
            .collect::<Result<_>>()?;
        Source::Transform { parts, plan }
    };
    let summed: Vec<Vec<Vec<Vec<Complex>>>> = (0..points)
        .into_par_iter()
        .map(|q| forward(ctx, bloch, &selection, &source, &passes, q, &spheres[q]))
        .collect::<Result<_>>()?;
    drop(source);

    let count = frequencies.len();
    let kept_parts = passes.kept();
    let cell_volume = bloch.cell().volume();
    let prefactor = 2.0 / (points as f64 * cell_volume);
    let mut per_stage: Vec<Vec<Vec<QPoint>>> = (0..stages)
        .map(|_| (0..count).map(|_| Vec::with_capacity(points)).collect())
        .collect();
    let mut complete_per_stage: Vec<Vec<Vec<QPoint>>> = (0..stages)
        .map(|_| {
            (0..if complete { count } else { 0 })
                .map(|_| Vec::with_capacity(points))
                .collect()
        })
        .collect();
    // Largest |D| per stage and frequency, and the largest of the two odd
    // halves it is the difference of: their ratio is the relative departure
    // of the states from time-reversal symmetry, whatever the frequency.
    let mut odd_largest = vec![vec![0.0_f64; count]; stages];
    let mut odd_scale = vec![vec![0.0_f64; count]; stages];
    for q in 0..points {
        ctx.check_cancelled()?;
        let sphere = &spheres[q];
        let size = sphere.vectors.len();
        // −q as a mesh point, and where −(q+G) sits among its plane waves.
        let coordinates = mesh_coordinates(mesh, q);
        let minus_coordinates: [usize; 3] =
            std::array::from_fn(|a| (mesh[a] - coordinates[a]) % mesh[a]);
        let minus = (minus_coordinates[0] * mesh[1] + minus_coordinates[1]) * mesh[2]
            + minus_coordinates[2];
        let lookup: HashMap<[i32; 3], usize> = spheres[minus]
            .vectors
            .iter()
            .enumerate()
            .map(|(index, g)| (*g, index))
            .collect();
        let mut partner = Vec::with_capacity(size);
        for g in &sphere.vectors {
            // q + (−q)_mesh is a reciprocal vector with components 0 or 1.
            let image: [i32; 3] = std::array::from_fn(|a| -g[a] - i32::from(coordinates[a] > 0));
            let Some(&index) = lookup.get(&image) else {
                return Err(numeric(
                    "qemicore_wannier::polarisation::ladder",
                    format!(
                        "plane wave {g:?} of mesh point {q} has no partner at the opposite mesh point"
                    ),
                ));
            };
            partner.push(index);
        }
        let opposite = spheres[minus].vectors.len();
        for frequency in 0..count {
            // Per part kept, the lower triangle of H (even parts) or D (odd
            // parts), cumulative over the stages.
            let mut totals = vec![vec![Complex::ZERO; size * size]; kept_parts.len()];
            let mut odd_halves = vec![vec![(Complex::ZERO, Complex::ZERO); size * size]; 4];
            for stage in 0..stages {
                for (rank, &part) in kept_parts.iter().enumerate() {
                    let slot_of = rank * count + frequency;
                    let here = &summed[q][stage][slot_of];
                    let there = &summed[minus][stage][slot_of];
                    let total = &mut totals[rank];
                    let mirrored = |row: usize, column: usize| {
                        hermitian_element(there, opposite, partner[row], partner[column]).conj()
                    };
                    if part < 2 {
                        // H = F(q) + [F_{−G,−G'}(−q)]*.
                        for column in 0..size {
                            for row in column..size {
                                let reverse = mirrored(row, column);
                                total[column * size + row] += here[column * size + row] + reverse;
                            }
                        }
                    } else {
                        // D = F(q) − [F_{−G,−G'}(−q)]*, measured against
                        // its two halves.
                        let halves = &mut odd_halves[part];
                        for column in 0..size {
                            for row in column..size {
                                let reverse = mirrored(row, column);
                                let slot = column * size + row;
                                total[slot] += here[slot] - reverse;
                                halves[slot].0 += here[slot];
                                halves[slot].1 += reverse;
                                odd_largest[stage][frequency] = odd_largest[stage][frequency]
                                    .max(total[slot].scale(prefactor).abs());
                                odd_scale[stage][frequency] = odd_scale[stage][frequency].max(
                                    halves[slot].0.abs().max(halves[slot].1.abs()) * prefactor,
                                );
                            }
                        }
                    }
                }
                let even = &totals[0];
                let mut matrix = CMatrix::zeros(size, size);
                for column in 0..size {
                    for row in column..size {
                        let value = even[column * size + row].scale(prefactor);
                        if row == column {
                            matrix.set(row, row, Complex::real(value.re));
                        } else {
                            matrix.set(row, column, value);
                            matrix.set(column, row, value.conj());
                        }
                    }
                }
                if complete {
                    // P = H(e_r) + i H(e_i) + D(o_r) + i D(o_i), each part
                    // Hermitian with a real diagonal.
                    let mut whole = CMatrix::zeros(size, size);
                    for (rank, &part) in kept_parts.iter().enumerate() {
                        let lower = &totals[rank];
                        let turn = if part % 2 == 1 {
                            Complex::I
                        } else {
                            Complex::ONE
                        };
                        for column in 0..size {
                            for row in column..size {
                                let value = lower[column * size + row].scale(prefactor);
                                if row == column {
                                    let add = turn.scale(value.re);
                                    whole.set(row, row, whole.get(row, row) + add);
                                } else {
                                    whole.set(row, column, whole.get(row, column) + turn * value);
                                    whole.set(
                                        column,
                                        row,
                                        whole.get(column, row) + turn * value.conj(),
                                    );
                                }
                            }
                        }
                    }
                    complete_per_stage[stage][frequency].push(QPoint {
                        vectors: sphere.vectors.clone(),
                        squares: sphere.squares.clone(),
                        matrix: whole,
                    });
                }
                per_stage[stage][frequency].push(QPoint {
                    vectors: sphere.vectors.clone(),
                    squares: sphere.squares.clone(),
                    matrix,
                });
            }
        }
    }
    let assemble = |per_stage: Vec<Vec<Vec<QPoint>>>| -> Vec<Vec<Polarisation>> {
        per_stage
            .into_iter()
            .enumerate()
            .map(|(stage, frequencies)| {
                frequencies
                    .into_iter()
                    .map(|stage_points| Polarisation {
                        mesh,
                        bands: band_counts[stage],
                        cutoff: controls.cutoff,
                        target: named
                            .iter()
                            .copied()
                            .filter(|&band| band < band_counts[stage])
                            .collect(),
                        cell_volume,
                        points: stage_points,
                        kept: kept[stage],
                        removed: removed[stage],
                        smallest_gap: smallest[stage],
                    })
                    .collect()
            })
            .collect()
    };
    let polarisations = assemble(per_stage);
    let complete = assemble(complete_per_stage);
    let odd = (0..stages)
        .map(|stage| {
            (0..count)
                .map(|frequency| {
                    let (odd, scale) = (odd_largest[stage][frequency], odd_scale[stage][frequency]);
                    if odd == 0.0 { 0.0 } else { odd / scale }
                })
                .collect()
        })
        .collect();
    Ok(Summed {
        polarisations,
        complete,
        odd,
        reduced,
    })
}
