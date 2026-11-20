//! A smooth, permutation-invariant descriptor of a small molecule of fixed
//! composition: power means of inverse distances, bag by bag.
//!
//! # Why not the Coulomb spectrum, and why not sorted distances
//!
//! The reference descriptor ([`super::descriptor`]) has `N` numbers for
//! `3N − 6` internal coordinates, so it cannot separate geometries beyond
//! four atoms, and it has no Jacobian where two eigenvalues meet. Sorting the
//! inverse distances within each element pair (the "bag of bonds" of Hansen
//! et al. 2015) fixes the first and not the second: a sorted list has a kink
//! wherever two of its entries are equal, which for water is every geometry
//! with two equal O–H bonds. A learned force needs a descriptor that is
//! differentiable everywhere it is used.
//!
//! # The descriptor
//!
//! The atoms are grouped by element, and the pairs by the elements they join:
//! one *bag* per unordered element pair `(A, B)`, `A ≤ B`, holding the
//! inverse distances `vᵢ = 1/r` of its `m` pairs. A bag is summarised by its
//! first `m` power means
//!
//! ```text
//! M_k = ((1/m) Σᵢ vᵢᵏ)^(1/k),   k = 1, …, m,
//! ```
//!
//! which are symmetric in the bag's members, so renumbering atoms of one
//! element permutes a bag and leaves the features unchanged. For positive
//! `vᵢ` they determine the power sums `pₖ = m·M_kᵏ`, and the first `m` power
//! sums determine the multiset `{vᵢ}` (Newton's identities give the
//! coefficients of `Π(t − vᵢ)`), so nothing about a bag's distances is lost.
//! Every `M_k` is a smooth function of positive `vᵢ`, and so of the nuclear
//! positions while the nuclei are distinct; the Jacobian exists everywhere
//! and is
//!
//! ```text
//! ∂M_k/∂vᵢ = (vᵢ/M_k)^(k−1) / m,        ∂vᵢ/∂R_A = −(R_A − R_B)/r³ for pair i = (A, B).
//! ```
//!
//! Near a geometry where two members of a bag are equal the features vary
//! only at second order in their difference, which is the symmetry of the
//! energy itself, not a defect: at the symmetric geometry the learned
//! gradient along the antisymmetric displacement is exactly zero, as it
//! must be. Invariance under translation and rotation holds because only
//! distances enter.
//!
//! Power means are taken against the bag's largest member,
//! `M_k = v_max·((1/m) Σ (vᵢ/v_max)ᵏ)^(1/k)`, so no power underflows.
//!
//! # What it is and is not
//!
//! The length is `N(N − 1)/2`, the number of pairs. With the bags' multisets
//! known, a molecule of up to three atoms is determined up to rotation,
//! reflection and the exchange of like atoms; beyond three atoms the
//! multisets of distances by element pair are known to coincide for some
//! distinct geometries, and injectivity is not claimed. Enantiomers share a
//! descriptor, as they share an energy. The composition is part of the
//! descriptor's identity ([`contract`]): a rung trained on water is bound to
//! the composition `H₂O`, and a molecule of another stoichiometry is refused,
//! not padded.
//!
//! High power means of a large bag crowd towards its largest member, so
//! their differences carry information to fewer and fewer digits; the
//! descriptor is for small molecules and [`MAX_ATOMS`] says how small.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::descriptor::{Contract, Descriptor};
use super::{invalid, too_large};

/// Name of the descriptor; the composition follows it in a contract.
pub const NAME: &str = "pair-power-means";
/// Its version; moves whenever [`run`] would return a different number.
pub const VERSION: u32 = 1;
/// Most atoms: at most 120 features, and a largest bag of 120 power means.
pub const MAX_ATOMS: usize = 16;

/// Options of the descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// The composition every configuration must have: atomic numbers with
    /// their counts, in any order, each element once.
    pub composition: Vec<(u8, usize)>,
    /// Also return the Jacobian with respect to the Cartesian coordinates.
    pub jacobian: bool,
}

/// One bag: the element pair, the atom pairs it holds, and where its
/// features start.
struct Bag {
    pairs: Vec<(usize, usize)>,
    offset: usize,
}

/// The composition in ascending atomic number, refusing a malformed one.
fn canonical(composition: &[(u8, usize)]) -> Result<Vec<(u8, usize)>> {
    let mut sorted = composition.to_vec();
    sorted.sort_unstable();
    let atoms: usize = sorted.iter().map(|entry| entry.1).sum();
    if sorted.is_empty()
        || sorted
            .iter()
            .any(|&(z, count)| z == 0 || z > 118 || count == 0)
        || sorted.windows(2).any(|pair| pair[0].0 == pair[1].0)
    {
        return Err(invalid(
            "invariants.composition",
            "a composition lists each element once, with an atomic number from 1 to 118 and \
             a positive count",
        ));
    }
    if atoms < 2 {
        return Err(invalid(
            "invariants.composition",
            "one atom has no geometry to describe",
        ));
    }
    if atoms > MAX_ATOMS {
        return Err(too_large(format!(
            "a composition of {atoms} atoms; the ceiling is {MAX_ATOMS}"
        )));
    }
    Ok(sorted)
}

/// The identity a rung trained on this descriptor is bound to: the name
/// with the composition, `pair-power-means:1x2,8x1` for water.
///
/// # Errors
/// As the composition check of [`run`].
pub fn contract(composition: &[(u8, usize)]) -> Result<Contract> {
    let sorted = canonical(composition)?;
    let atoms: usize = sorted.iter().map(|entry| entry.1).sum();
    let label: Vec<String> = sorted
        .iter()
        .map(|(z, count)| format!("{z}x{count}"))
        .collect();
    Ok(Contract {
        name: format!("{NAME}:{}", label.join(",")),
        version: VERSION,
        length: atoms * (atoms - 1) / 2,
    })
}

/// Power means of inverse distances by element pair, and on request their
/// Jacobian.
///
/// `atomic_numbers` and `coordinates` (Bohr) are in the same atom order; the
/// molecule must have exactly the composition of `settings`. Jacobian rows
/// follow that order, `x, y, z` within an atom, in Bohr⁻¹ per Bohr.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed composition, mismatched lengths,
/// a molecule of another composition, a non-finite coordinate, or two
/// nuclei at one point; [`QError::Unsupported`] past [`MAX_ATOMS`]; the
/// context's memory and cancellation refusals.
pub fn run(
    ctx: &Ctx,
    atomic_numbers: &[u8],
    coordinates: &[[f64; 3]],
    settings: &Settings,
) -> Result<Descriptor> {
    ctx.check_cancelled()?;
    let contract = contract(&settings.composition)?;
    let sorted = canonical(&settings.composition)?;
    let atoms = atomic_numbers.len();
    if coordinates.len() != atoms {
        return Err(invalid(
            "invariants",
            format!("{atoms} atomic numbers and {} positions", coordinates.len()),
        ));
    }
    let mut found: Vec<(u8, usize)> = Vec::new();
    for &z in atomic_numbers {
        match found.iter_mut().find(|entry| entry.0 == z) {
            Some(entry) => entry.1 += 1,
            None => found.push((z, 1)),
        }
    }
    found.sort_unstable();
    if found != sorted {
        return Err(invalid(
            "invariants",
            format!(
                "a molecule of composition {found:?} given to a descriptor of composition \
                 {sorted:?}; this descriptor describes one stoichiometry"
            ),
        ));
    }
    if coordinates.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("invariants", "a non-finite coordinate"));
    }

    let length = contract.length;
    let _memory = Reservation::new(
        ctx,
        8 * (length as u64)
            * if settings.jacobian {
                3 * atoms as u64 + 2
            } else {
                2
            },
    )?;
    let bags = bags(atomic_numbers, &sorted);
    let mut features = vec![0.0; length];
    let mut jacobian = settings.jacobian.then(|| vec![0.0; 3 * atoms * length]);
    for bag in &bags {
        ctx.check_cancelled()?;
        let mut inverse = Vec::with_capacity(bag.pairs.len());
        for &(a, b) in &bag.pairs {
            let r = separation(&coordinates[a], &coordinates[b]);
            let v = 1.0 / r;
            if !(r > 0.0 && v.is_finite()) {
                return Err(invalid(
                    "invariants",
                    format!("atoms {a} and {b} coincide, or are too close to represent"),
                ));
            }
            inverse.push(v);
        }
        let m = inverse.len();
        let largest = inverse.iter().fold(0.0_f64, |held, &v| held.max(v));
        for k in 1..=m {
            let mut sum = 0.0;
            for &v in &inverse {
                sum += (v / largest).powi(exponent(k));
            }
            #[allow(clippy::cast_precision_loss)]
            let mean = largest * (sum / m as f64).powf(1.0 / k as f64);
            features[bag.offset + k - 1] = mean;
            let Some(jacobian) = jacobian.as_mut() else {
                continue;
            };
            for (&(a, b), &v) in bag.pairs.iter().zip(&inverse) {
                #[allow(clippy::cast_precision_loss)]
                let weight = (v / mean).powi(exponent(k - 1)) / m as f64;
                // ∂v/∂R_a = −(R_a − R_b) v³, and the opposite for R_b.
                let scale = -weight * v * v * v;
                for axis in 0..3 {
                    let delta = scale * (coordinates[a][axis] - coordinates[b][axis]);
                    jacobian[(3 * a + axis) * length + bag.offset + k - 1] += delta;
                    jacobian[(3 * b + axis) * length + bag.offset + k - 1] -= delta;
                }
            }
        }
    }
    if features.iter().any(|value| !value.is_finite())
        || jacobian
            .as_ref()
            .is_some_and(|rows| rows.iter().any(|value| !value.is_finite()))
    {
        return Err(QError::Numeric {
            operation: "pair-power-means".into(),
            message: "a power mean or its derivative is not finite".into(),
        });
    }
    Ok(Descriptor {
        contract,
        features,
        jacobian,
    })
}

/// The bags in canonical order: element pairs `(A, B)`, `A ≤ B`, ascending,
/// each listing its atom pairs in input order.
fn bags(atomic_numbers: &[u8], sorted: &[(u8, usize)]) -> Vec<Bag> {
    let mut bags = Vec::new();
    let mut offset = 0;
    for (i, &(first, _)) in sorted.iter().enumerate() {
        for &(second, _) in &sorted[i..] {
            let mut pairs = Vec::new();
            for a in 0..atomic_numbers.len() {
                for b in a + 1..atomic_numbers.len() {
                    let (za, zb) = (atomic_numbers[a], atomic_numbers[b]);
                    if (za == first && zb == second) || (za == second && zb == first) {
                        pairs.push((a, b));
                    }
                }
            }
            if !pairs.is_empty() {
                let count = pairs.len();
                bags.push(Bag { pairs, offset });
                offset += count;
            }
        }
    }
    bags
}

/// A power that fits `powi`: bags hold at most `MAX_ATOMS²/2` pairs.
fn exponent(k: usize) -> i32 {
    i32::try_from(k).unwrap_or(i32::MAX)
}

fn separation(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut sum = 0.0;
    for axis in 0..3 {
        sum += (a[axis] - b[axis]) * (a[axis] - b[axis]);
    }
    sum.sqrt()
}
