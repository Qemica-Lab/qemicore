//! The two largest primitive families without their vectors.
//!
//! The one-electron classes `V(−1)_a` and `V(+1)_i` have `2m³ + m`
//! primitives per spin, each a vector over a sector with one electron fewer
//! or more than the reference: `a_{uσ}` and `a†_{tτ} a_{vτ} a_{uσ}`, or
//! `a†_{tσ}` and `a†_{tσ} a†_{uτ} a_{vτ}`. Held explicitly they are what the
//! evaluation's memory grows with, as `m³` times a sector. What the strongly
//! contracted energy needs of a family `Φ` is two matrices among its
//! primitives, the overlap `ΦᵀΦ` and `Φᵀ H_act Φ`: the quantities
//! density-matrix formulations write as a three-particle density matrix and
//! a four-particle one contracted with the integrals. This module forms
//! both from vectors of the *reference's* sector only, without the
//! four-particle matrix and without the family.
//!
//! # The contraction
//!
//! Every primitive is one ladder operator on a **pair vector**: with
//! `|P⟩ ∈ {|0⟩, a†_{tτ} a_{vτ}|0⟩}`, `2m² + 1` vectors of the reference's
//! sector,
//!
//! - `a†_{tσ} a†_{uτ} a_{vτ}|0⟩ = a†_{tσ}|uv,τ⟩`, and
//! - `a†_{tτ} a_{vτ} a_{uσ}|0⟩ = a_{uσ}|tv,τ⟩ − δ_{tu} δ_{τσ} a_{vσ}|0⟩`.
//!
//! So with `Z_{uP} = c_u|P⟩`, `c_u` the ladder operator of the family, the
//! overlap is the transition density `⟨P′|c†_{u′} c_u|P⟩` between pair
//! vectors, and the Hamiltonian is moved through the ladder operator
//! instead of being applied in the other sector:
//!
//! `H c_u|P⟩ = c_u H|P⟩ + [H, c_u]|P⟩`,
//!
//! `[H, a_{uσ}] = −Σ_q (h_uq − Σ_s (us|sq)) a_{qσ} − Σ_q a_{qσ} G^{uq}`,
//! `[H, a†_{tσ}] = Σ_q h_tq a†_{qσ} + Σ_q a†_{qσ} G^{tq}`,
//! `G^{uq} = Σ_rs (uq|rs) E_rs`,
//!
//! for `H = Σ h_pq E_pq + ½ Σ (pq|rs)(E_pq E_rs − δ_qr E_ps)` in real
//! orbitals. `H|P⟩` is one application of the active Hamiltonian per pair
//! vector, in the reference's sector, and the commutator is a sum of
//! one-body operators applied to pair vectors: the integrals are
//! contracted into `G^{uq}|P⟩` before any product with a bra is taken,
//! which is what keeps the four-particle matrix from appearing. Each
//! matrix element is then `⟨P′|c†_{u′}|W_{uP}⟩` with `W_{uP} = H c_u|P⟩`
//! assembled that way; `W` is one vector at a time.
//!
//! Kollmar, Sivalingam, Guo and Neese, J. Chem. Phys. 155, 234104 (2021),
//! is where NEVPT2 without the four-particle density matrix, at the cost
//! of the three-particle one, is established, and is the reason this route
//! exists. The working equations above are this module's own, derived from
//! the commutators as written and checked against the explicit vectors; no
//! equation or contraction scheme of that paper is used.
//!
//! # Cost
//!
//! `2m² + 1` pair vectors and their images under `H` are kept, `O(m² D)`
//! for a reference sector of `D` determinants; `m²` vectors `E_rs|P⟩` are
//! held while one pair vector is processed. The work is `O(m⁶ D)` ladder
//! applications — the contraction of `G^{uq}|P⟩` and the products with the
//! bras — which is the cost of a three-particle density matrix, and two
//! matrices of `(2m³ + m)²` numbers per spin are returned. The explicit
//! family holds `(2m³ + m)` vectors of the other sector instead.
//!
//! # The basis
//!
//! The overlap is diagonalised and the family's span is held in the
//! orthonormal combinations `Λ^{-1/2} Uᵀ Φ` of its eigenvectors, the
//! largest `min(primitives, dimension)` of them — the rank the explicit
//! basis has — with every direction whose eigenvalue is at or under
//! [`RANK`] of the largest set to zero: such a direction carries that
//! fraction of a perturber's norm at most, and its Hamiltonian elements
//! are roundoff divided by the eigenvalue. Unlike the explicit bases this
//! one depends on a threshold.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};

use super::super::frame::{SectorTable, dot, internal};
use super::algebra::{Active, Family, Spin};
use crate::{active::ActiveHamiltonian, casci::ladder};

/// Eigenvalue of a family's overlap matrix, relative to its largest, at or
/// under which a direction is left out of the contracted basis.
pub(in crate::mrpt) const RANK: f64 = 1e-10;

/// A family as its matrices: each primitive in an orthonormal basis of the
/// family's span, `rank × primitives` column-major, and `Qᵀ(H − E)Q` there.
pub(super) struct Contracted {
    pub(super) map: Vec<f64>,
    pub(super) excitation: Matrix<f64>,
}

/// `a†_{t,spin} a_{v,spin} x` within one sector.
fn hop(table: &SectorTable, t: usize, v: usize, spin: Spin, x: &[f64], out: &mut [f64]) {
    for (&state, &amplitude) in table.determinants.iter().zip(x) {
        if amplitude == 0.0 {
            continue;
        }
        if let Some((without, first)) = ladder(state, 2 * v + spin, false)
            && let Some((target, second)) = ladder(without, 2 * t + spin, true)
            && let Some(at) = table.position(target)
        {
            out[at] += first * second * amplitude;
        }
    }
}

/// `out += factor · c x`, with `c` the ladder operator on spin orbital
/// `bit` taking the sector of `from` to that of `to`.
fn step(
    from: &SectorTable,
    to: &SectorTable,
    bit: usize,
    create: bool,
    factor: f64,
    x: &[f64],
    out: &mut [f64],
) -> Result<()> {
    for (&state, &amplitude) in from.determinants.iter().zip(x) {
        if amplitude == 0.0 {
            continue;
        }
        if let Some((target, sign)) = ladder(state, bit, create) {
            let at = to
                .position(target)
                .ok_or_else(|| internal("a ladder operator left its sector"))?;
            out[at] += factor * sign * amplitude;
        }
    }
    Ok(())
}

/// The overlap and Hamiltonian matrices of a dressed family among its
/// primitives, by the contraction of the module documentation, and from
/// them the family's contracted basis of `rank` directions.
///
/// # Errors
/// Cancellation, eigensolver failures, and an internal error for a family
/// that is not one of the two dressed ones or a ladder operator that
/// leaves its sector.
#[allow(
    clippy::too_many_lines,
    reason = "the pair vectors, the two matrices and the basis read in order"
)]
pub(super) fn build(
    ctx: &Ctx,
    active: &Active,
    integrals: &ActiveHamiltonian,
    family: Family,
    sector: usize,
    rank: usize,
) -> Result<Contracted> {
    let (create, sigma) = match family {
        Family::AnnihilateDressed(spin) => (false, spin),
        Family::CreateDressed(spin) => (true, spin),
        _ => return Err(internal("a family without a contracted form")),
    };
    let m = active.orbitals;
    let source = &active.sectors[active.reference];
    let target = &active.sectors[sector];
    let (d, reached) = (source.dimension(), target.dimension());
    let eri =
        |p: usize, q: usize, r: usize, s: usize| integrals.two_body[((p * m + q) * m + r) * m + s];
    // The one-body part of the commutator, with its sign.
    let sign = if create { 1.0 } else { -1.0 };
    let one = |u: usize, q: usize| {
        let mut value = integrals.one_body.get(u, q);
        if !create {
            for s in 0..m {
                value -= eri(u, s, s, q);
            }
        }
        sign * value
    };

    // The pair vectors and their images under the active Hamiltonian.
    let pairs = 1 + 2 * m * m;
    let mut vectors = vec![0.0; pairs * d];
    vectors[..d].copy_from_slice(&active.state);
    for tau in 0..2 {
        for t in 0..m {
            for v in 0..m {
                let at = 1 + (tau * m + t) * m + v;
                hop(
                    source,
                    t,
                    v,
                    tau,
                    &active.state,
                    &mut vectors[at * d..(at + 1) * d],
                );
            }
        }
    }
    let mut images = vec![0.0; pairs * d];
    for (image, vector) in images.chunks_mut(d).zip(vectors.chunks(d)) {
        ctx.check_cancelled()?;
        source.apply(vector, image);
    }

    // `⟨P′|c†_{u′} c_u|P⟩` and `⟨P′|c†_{u′} H c_u|P⟩` at `(u′·pairs + P′,
    // u·pairs + P)`.
    let size = m * pairs;
    let mut overlap = vec![0.0; size * size];
    let mut hamiltonian = vec![0.0; size * size];
    let mut excited = vec![0.0; m * m * d];
    let mut contracted = vec![0.0; d];
    let mut ket = vec![0.0; reached];
    let mut image = vec![0.0; reached];
    let mut back = vec![0.0; d];
    for (p, (vector, applied)) in vectors.chunks(d).zip(images.chunks(d)).enumerate() {
        ctx.check_cancelled()?;
        // `E_rs|P⟩` for every pair, once per pair vector.
        excited.fill(0.0);
        for r in 0..m {
            for s in 0..m {
                let out = &mut excited[(r * m + s) * d..(r * m + s + 1) * d];
                for spin in 0..2 {
                    hop(source, r, s, spin, vector, out);
                }
            }
        }
        for u in 0..m {
            ket.fill(0.0);
            step(source, target, 2 * u + sigma, create, 1.0, vector, &mut ket)?;
            image.fill(0.0);
            step(
                source,
                target,
                2 * u + sigma,
                create,
                1.0,
                applied,
                &mut image,
            )?;
            for q in 0..m {
                let bit = 2 * q + sigma;
                step(source, target, bit, create, one(u, q), vector, &mut image)?;
                contracted.fill(0.0);
                for (pair, part) in excited.chunks(d).enumerate() {
                    let element = eri(u, q, pair / m, pair % m);
                    if element != 0.0 {
                        for (value, &x) in contracted.iter_mut().zip(part) {
                            *value += element * x;
                        }
                    }
                }
                step(source, target, bit, create, sign, &contracted, &mut image)?;
            }
            let column = u * pairs + p;
            for other in 0..m {
                for (held, matrix) in [(&ket, &mut overlap), (&image, &mut hamiltonian)] {
                    back.fill(0.0);
                    step(
                        target,
                        source,
                        2 * other + sigma,
                        !create,
                        1.0,
                        held,
                        &mut back,
                    )?;
                    for (row, bra) in vectors.chunks(d).enumerate() {
                        matrix[column * size + other * pairs + row] = dot(bra, &back);
                    }
                }
            }
        }
    }
    drop((vectors, images, excited));

    // Each primitive over the `Z_{uP}`.
    let count = family.count(m);
    let at = |u: usize, pair: usize| u * pairs + pair;
    let mut terms: Vec<Vec<(usize, f64)>> = Vec::with_capacity(count);
    terms.extend((0..m).map(|u| vec![(at(u, 0), 1.0)]));
    for tau in 0..2 {
        for first in 0..m {
            for second in 0..m {
                for third in 0..m {
                    // Annihilating: `a†_{tτ} a_{vτ} a_{uσ}` at `(t, v, u)`;
                    // creating: `a†_{tσ} a†_{uτ} a_{vτ}` at `(t, u, v)`.
                    let mut list = if create {
                        vec![(at(first, 1 + (tau * m + second) * m + third), 1.0)]
                    } else {
                        vec![(at(third, 1 + (tau * m + first) * m + second), 1.0)]
                    };
                    if !create && first == third && tau == sigma {
                        list.push((at(second, 0), -1.0));
                    }
                    terms.push(list);
                }
            }
        }
    }
    let among = |matrix: &[f64]| -> Matrix<f64> {
        let mut out = Matrix::square(count);
        for (j, ket) in terms.iter().enumerate() {
            for (i, bra) in terms.iter().enumerate().take(j + 1) {
                let mut value = 0.0;
                for &(row, left) in bra {
                    for &(column, right) in ket {
                        // The two triangles of a symmetric matrix, averaged.
                        value += 0.5
                            * left
                            * right
                            * (matrix[column * size + row] + matrix[row * size + column]);
                    }
                }
                out.set(i, j, value);
                out.set(j, i, value);
            }
        }
        out
    };
    let gram = among(&overlap);
    let energy = among(&hamiltonian);
    drop((overlap, hamiltonian));

    let (values, rotation) = linalg::eigh(ctx, &gram)?;
    let largest = values.last().copied().unwrap_or(0.0);
    // The largest `rank` eigenvalues, largest first; those at or under the
    // cut keep their place with a zero row.
    let kept: Vec<Option<(usize, f64)>> = (0..rank)
        .map(|k| {
            let from = count.checked_sub(k + 1)?;
            (values[from] > RANK * largest).then(|| (from, values[from]))
        })
        .collect();
    let mut map = vec![0.0; rank * count];
    for (k, entry) in kept.iter().enumerate() {
        if let Some((from, value)) = *entry {
            let scale = value.sqrt();
            for (mu, &component) in rotation.column(from).iter().enumerate() {
                map[mu * rank + k] = scale * component;
            }
        }
    }
    // `Λ^{-1/2} Uᵀ (K − E G) U Λ^{-1/2}`.
    let mut excitation = Matrix::square(rank);
    let mut applied = vec![0.0; count];
    for (k, entry) in kept.iter().enumerate() {
        ctx.check_cancelled()?;
        let Some((from, value)) = *entry else {
            continue;
        };
        let column = rotation.column(from);
        for (mu, target) in applied.iter_mut().enumerate() {
            *target = (0..count).fold(0.0, |sum, nu| sum + energy.get(mu, nu) * column[nu]);
        }
        for (j, other) in kept.iter().enumerate().take(k + 1) {
            let Some((bra, weight)) = *other else {
                continue;
            };
            let mut element = dot(rotation.column(bra), &applied) / (value * weight).sqrt();
            if j == k {
                element -= active.energy;
            }
            excitation.set(j, k, element);
            excitation.set(k, j, element);
        }
    }
    Ok(Contracted { map, excitation })
}
