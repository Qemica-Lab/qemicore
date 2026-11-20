//! Preparation of a matrix-product state by sequential generation.
//!
//! # The construction
//!
//! A matrix-product state of bond dimension `χ` is the output of a chain of
//! isometries acting on one small register that is passed along the chain
//! (Schön *et al.* 2005). With the state right-canonical, the tensor of site
//! `k` is an isometry from the bond on its left to the site and the bond on
//! its right,
//!
//! ```text
//! V_k |l⟩_bond |00⟩_site = Σ_{s,r} A_k[s]_{l r} |r⟩_bond |s⟩_site
//! ```
//!
//! and applying `V_0, V_1, …, V_{n−1}` in turn to `|0⟩_bond |0…0⟩` leaves the
//! state on the site qubits and the bond register in `|0⟩`, because the last
//! bond has dimension one. The bond register has `⌈log₂ χ⌉` qubits; site `k`
//! is the two qubits `2k` (α) and `2k + 1` (β), so the prepared register is
//! the Jordan–Wigner register of the *site order* of the state.
//!
//! # Synthesis of the isometries
//!
//! Each `V_k` is fixed only on the `χ_k` inputs `|l⟩|00⟩`, and it is real. It
//! is lowered as a product of Householder reflections, one per input: with
//! the images of the earlier inputs already in place, the reflection
//! `1 − 2|w⟩⟨w|` with `w ∝ v − e` exchanges the next image `v` and its input
//! basis state `e` and leaves the earlier basis states alone, because `w` is
//! orthogonal to them. A reflection about `|w⟩` is the rotation-tree
//! preparation of `w` from `qemicore_qir::state_prep`, a multiply controlled
//! `Z` about `|0…0⟩`, and the inverse preparation. Where `v` is close to `e`
//! the difference is ill-conditioned, so `w ∝ v + e` is used instead, which
//! sends `v` to `−e`, and a second multiply controlled `Z` about `e` repairs
//! the sign. Everything is an exact operator identity on the inputs: no
//! phase is left over and nothing is approximated.
//!
//! A site whose left bond has dimension one is a state preparation and is
//! lowered as one.
//!
//! # Cost
//!
//! On `q = ⌈log₂ max(χ_k, χ_{k+1})⌉ + 2` qubits a reflection costs two
//! preparations, `2(2^q − 1)` rotations and `2(2^q − 2)` CX gates, plus one
//! or two multiply controlled `Z`. A site therefore costs about `16 χ²`
//! rotations and as many CX gates, and the whole state `O(n χ²)` — the
//! scaling of the number of parameters of the isometries, with a constant
//! that a dedicated isometry synthesis would roughly halve. The rotations
//! have arbitrary angles; this is a logical circuit, not a fault-tolerant
//! compilation.

use std::ops::Range;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_qir::multi_control::{self, Kind};
use qemicore_qir::program::admit;
use qemicore_qir::state_prep::Prepare;

use crate::gates::GateCounts;
use crate::mps::{Mps, SiteTensor};
use crate::numeric::dot;
use crate::system::invalid;

/// Largest bond dimension a state may have.
pub const MAX_BOND: usize = 64;

/// How far the squared norm of the state may sit from one.
pub const NORM_TOLERANCE: f64 = 1e-10;

/// Squared distance between an image and its input basis state below which
/// the two are the same vector and no reflection is emitted.
const COINCIDENT: f64 = 1e-28;

/// Where the registers of a preparation sit in its circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registers {
    /// The `2n` system qubits; site `k` is qubits `2k` and `2k + 1`.
    pub system: Range<usize>,
    /// The bond register, returned to `|0⟩`.
    pub bond: Range<usize>,
    /// Clean scratch qubits of the multiply controlled gates, returned to
    /// `|0⟩`.
    pub scratch: Range<usize>,
}

/// A preparation circuit and what it is made of.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepared {
    /// The circuit, to be run from `|0…0⟩`.
    pub circuit: Circuit,
    /// The registers of the circuit.
    pub registers: Registers,
    /// Gate counts of the circuit as emitted.
    pub counts: GateCounts,
    /// The bond dimensions of the state that was prepared, after rank
    /// deficiency was removed.
    pub bond_dimensions: Vec<usize>,
    /// The orbital each site, and so each pair of system qubits, holds.
    pub ordering: Vec<usize>,
    /// Householder reflections emitted over all sites.
    pub reflections: usize,
}

/// Bits needed to hold a bond of dimension `dimension`.
fn bits(dimension: usize) -> usize {
    dimension.next_power_of_two().trailing_zeros() as usize
}

/// `1 − 2|w⟩⟨w|` applied to `x`.
fn reflect(w: &[f64], x: &mut [f64]) {
    let overlap = 2.0 * dot(w, x);
    for (a, b) in x.iter_mut().zip(w) {
        *a -= overlap * b;
    }
}

/// One factor of the isometry: a reflection about `w`, preceded in the
/// circuit by a sign flip of basis state `basis` when `flip` is set.
struct Reflection {
    w: Vec<f64>,
    basis: usize,
    flip: bool,
}

/// The reflections whose product, the first applied last, takes basis state
/// `4·l` to `columns[l]` for every `l`.
fn factor(mut columns: Vec<Vec<f64>>) -> Vec<Reflection> {
    let mut out = Vec::with_capacity(columns.len());
    for l in 0..columns.len() {
        let basis = 4 * l;
        let v = columns[l].clone();
        let alpha = v[basis];
        if (2.0 - 2.0 * alpha).abs() < COINCIDENT {
            continue;
        }
        let flip = alpha > 0.0;
        let mut w = v;
        w[basis] += if flip { 1.0 } else { -1.0 };
        let norm = dot(&w, &w).sqrt();
        for x in &mut w {
            *x /= norm;
        }
        for later in &mut columns[l + 1..] {
            reflect(&w, later);
            if flip {
                later[basis] = -later[basis];
            }
        }
        out.push(Reflection { w, basis, flip });
    }
    out
}

/// Append a sign flip of the basis state `basis` of the `local` qubits.
fn flip_basis_state(
    circuit: &mut Circuit,
    local: &[usize],
    basis: usize,
    scratch: &[usize],
) -> Result<()> {
    let zeros: Vec<usize> = local
        .iter()
        .enumerate()
        .filter(|&(position, _)| basis >> position & 1 == 0)
        .map(|(_, &q)| q)
        .collect();
    for &q in &zeros {
        circuit.gate(Gate::X, &[q])?;
    }
    let (target, controls) = local
        .split_last()
        .ok_or_else(|| invalid("mps_prep.register", "an empty register"))?;
    multi_control::emit(circuit, controls, *target, Kind::Z, scratch)?;
    for &q in &zeros {
        circuit.gate(Gate::X, &[q])?;
    }
    Ok(())
}

/// The images of the inputs `|l⟩|00⟩` under the isometry of one site, over
/// the local index `s + 4·r`.
fn images(site: &SiteTensor, bond_bits: usize) -> Vec<Vec<f64>> {
    (0..site.left())
        .map(|l| {
            let mut v = vec![0.0; 4 << bond_bits];
            for s in 0..4 {
                for r in 0..site.right() {
                    v[s + 4 * r] = site.get(s, l, r);
                }
            }
            v
        })
        .collect()
}

fn emit_site(
    ctx: &Ctx,
    circuit: &mut Circuit,
    site: &SiteTensor,
    local: &[usize],
    scratch: &[usize],
) -> Result<usize> {
    let columns = images(site, local.len() - 2);
    if columns.len() == 1 {
        Prepare::new(&columns[0])?.emit(ctx, circuit, local, false)?;
        return Ok(0);
    }
    let reflections = factor(columns);
    for reflection in reflections.iter().rev() {
        ctx.check_cancelled()?;
        if reflection.flip {
            flip_basis_state(circuit, local, reflection.basis, scratch)?;
        }
        let prepare = Prepare::new(&reflection.w)?;
        prepare.emit(ctx, circuit, local, true)?;
        flip_basis_state(circuit, local, 0, scratch)?;
        prepare.emit(ctx, circuit, local, false)?;
    }
    Ok(reflections.len())
}

/// Lower the preparation of `mps` from `|0…0⟩`.
///
/// The state is brought to right-canonical form first, which removes rank
/// deficiency and changes nothing else, and must be normalised to
/// [`NORM_TOLERANCE`]; one that is not is refused. The circuit prepares the
/// state on the Jordan–Wigner register of the state's *site order*
/// ([`Prepared::ordering`]): a state from a DMRG run in a permuted orbital
/// order is prepared in that order, and the Hamiltonian it is used with must
/// be mapped in the same one.
///
/// # Errors
/// [`QError::InvalidInput`] for a state that is not normalised;
/// [`QError::Unsupported`] above [`MAX_BOND`] or for a circuit past the
/// instruction ceiling of `qemicore_qir`; [`QError::Numeric`] from the gauge
/// change; [`QError::MemoryExceeded`]; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, mps: &Mps) -> Result<Prepared> {
    ctx.check_cancelled()?;
    let (canonical, norm) = mps.right_canonical(ctx)?;
    if (norm * norm - 1.0).abs() > NORM_TOLERANCE {
        return Err(invalid(
            "mps_prep.state",
            format!(
                "the squared norm is {}, further than {NORM_TOLERANCE:e} from one",
                norm * norm
            ),
        ));
    }
    let bond = canonical.max_bond();
    if bond > MAX_BOND {
        return Err(QError::Unsupported {
            what: format!("the sequential preparation of a state of bond dimension {bond}"),
            hint: Some(format!(
                "the dense isometries are lowered up to a bond dimension of {MAX_BOND}"
            )),
        });
    }
    let n = canonical.orbitals();
    let bond_bits = bits(bond);
    let scratch_count = multi_control::scratch(bond_bits + 1);
    let mut estimate = 0_u64;
    for site in canonical.sites() {
        let q = bits(site.left().max(site.right())) + 2;
        estimate =
            estimate.saturating_add((site.left() as u64) * ((8_u64 << q) + 8 * q as u64 + 16));
    }
    admit(ctx, estimate)?;

    let system = 2 * n;
    let scratch: Vec<usize> = (system + bond_bits..system + bond_bits + scratch_count).collect();
    let mut circuit = Circuit::new(system + bond_bits + scratch_count, 0)?;
    let mut reflections = 0;
    for (k, site) in canonical.sites().iter().enumerate() {
        ctx.check_cancelled()?;
        let width = bits(site.left().max(site.right()));
        let mut local = vec![2 * k, 2 * k + 1];
        local.extend(system..system + width);
        reflections += emit_site(ctx, &mut circuit, site, &local, &scratch)?;
    }
    Ok(Prepared {
        counts: GateCounts::of(&circuit),
        circuit,
        registers: Registers {
            system: 0..system,
            bond: system..system + bond_bits,
            scratch: system + bond_bits..system + bond_bits + scratch_count,
        },
        bond_dimensions: canonical.bond_dimensions(),
        ordering: canonical.ordering().to_vec(),
        reflections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The product of the reflections, applied to the basis states, gives
    /// back the columns it was factored from.
    #[test]
    fn the_reflections_reproduce_an_orthonormal_set_of_columns() {
        // Three orthonormal vectors in eight dimensions, by Gram–Schmidt of
        // a fixed set; inputs are the basis states 0, 4 (and 8 is outside
        // eight dimensions, so two columns).
        let raw = [
            vec![0.9, 0.1, -0.2, 0.3, 0.05, 0.4, -0.1, 0.2],
            vec![-0.2, 0.5, 0.1, 0.3, 0.8, -0.1, 0.2, 0.1],
        ];
        let mut columns: Vec<Vec<f64>> = Vec::new();
        for v in raw {
            crate::numeric::push_orthonormal(&mut columns, v);
        }
        let reflections = factor(columns.clone());
        assert_eq!(reflections.len(), 2);
        for (l, column) in columns.iter().enumerate() {
            let mut x = vec![0.0; 8];
            x[4 * l] = 1.0;
            for reflection in reflections.iter().rev() {
                if reflection.flip {
                    x[reflection.basis] = -x[reflection.basis];
                }
                reflect(&reflection.w, &mut x);
            }
            for (a, b) in x.iter().zip(column) {
                assert!((a - b).abs() < 1e-14, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn a_column_that_is_already_its_basis_state_needs_no_reflection() {
        let mut e0 = vec![0.0; 8];
        e0[0] = 1.0;
        let mut e4 = vec![0.0; 8];
        e4[4] = -1.0;
        let reflections = factor(vec![e0, e4]);
        assert_eq!(reflections.len(), 1);
        assert!(!reflections[0].flip);
    }
}
