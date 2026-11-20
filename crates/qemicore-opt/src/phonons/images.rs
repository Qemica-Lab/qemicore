//! Minimum images: which lattice translation a supercell force constant
//! belongs to.
//!
//! A force constant of the supercell couples a home-cell atom to an atom *and
//! all its periodic images*. To Fourier-transform it one translation must be
//! named, and the choice that makes the interpolation between commensurate
//! wave vectors smooth is the nearest image: the pair separation
//! `r_b + T − r_a` of smallest length over all supercell vectors `T`. When
//! several images are equally near — the pair lies on the boundary of the
//! supercell's Wigner–Seitz cell — the force constant is shared among them
//! with equal weights. Both are the standard treatment (Parlinski, Li and
//! Kawazoe 1997).
//!
//! At a commensurate wave vector every image carries the same phase and the
//! choice has no effect, which is why the result is exact there.

use qemicore_common::{QError, Result};

use super::lattice::{Mat3, inverse, length, row_times};
use super::supercell::Supercell;

/// Two images whose distances differ by less than this, in Bohr, are equally
/// near and share the force constant.
pub const IMAGE_TOLERANCE: f64 = 1e-6;
/// Largest number of supercell vectors searched in either direction along one
/// axis for the nearest image; more than this means a supercell too skewed to
/// be a sensible one.
pub const MAX_IMAGE_SEARCH: i32 = 64;

/// The nearest images of every (home atom, supercell atom) pair.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Images {
    /// `offsets[pair]..offsets[pair + 1]` indexes `translations`.
    offsets: Vec<usize>,
    /// Lattice translation of each nearest image, in primitive vectors.
    translations: Vec<[i32; 3]>,
    /// Length of the nearest separation of each pair, Bohr.
    distances: Vec<f64>,
    atoms: usize,
    /// Half the length of the shortest supercell vector, Bohr.
    inscribed_radius: f64,
}

impl Images {
    /// Tabulate the nearest images of a supercell.
    pub(super) fn new(supercell: &Supercell) -> Result<Self> {
        let to_fractional = inverse(&supercell.lattice).ok_or_else(|| QError::Internal {
            location: "phonons::images".into(),
            message: "the supercell lattice of a validated crystal is singular".into(),
        })?;
        // `f_i = Σ_α v_α (A⁻¹)_αi`, so `|f_i| ≤ |v| · ‖column i of A⁻¹‖`.
        let reach = [0, 1, 2].map(|i| length([0, 1, 2].map(|alpha| to_fractional[alpha][i])));
        let atoms = supercell.atoms();
        let pairs = supercell.primitive_atoms * atoms;
        let mut offsets = Vec::with_capacity(pairs + 1);
        let mut translations = Vec::with_capacity(pairs);
        let mut distances = Vec::with_capacity(pairs);
        offsets.push(0);
        for home in 0..supercell.primitive_atoms {
            for (other, image) in supercell.images.iter().enumerate() {
                let separation = [0, 1, 2]
                    .map(|axis| supercell.cartesian[other][axis] - supercell.cartesian[home][axis]);
                let nearest = nearest(supercell, &to_fractional, reach, separation)?;
                for shift in &nearest.shifts {
                    // The image moved by `shift` supercell vectors sits in the
                    // cell `l + shift · M` of the primitive lattice.
                    translations.push([0, 1, 2].map(|i| {
                        image.translation[i]
                            + (0..3)
                                .map(|j| shift[j] * supercell.matrix[j][i])
                                .sum::<i32>()
                    }));
                }
                offsets.push(translations.len());
                distances.push(nearest.distance);
            }
        }
        Ok(Self {
            offsets,
            translations,
            distances,
            atoms,
            inscribed_radius: 0.5 * shortest_vector(supercell, reach)?,
        })
    }

    /// Radius of the largest sphere inside the supercell's Wigner–Seitz cell:
    /// half the length of its shortest lattice vector, Bohr.
    pub(super) fn inscribed_radius(&self) -> f64 {
        self.inscribed_radius
    }

    /// The lattice translations the pair's force constant is shared among.
    pub(super) fn of(&self, home: usize, other: usize) -> &[[i32; 3]] {
        let pair = home * self.atoms + other;
        &self.translations[self.offsets[pair]..self.offsets[pair + 1]]
    }

    /// Length of the pair's nearest separation, Bohr.
    pub(super) fn distance(&self, home: usize, other: usize) -> f64 {
        self.distances[home * self.atoms + other]
    }
}

/// Length of the shortest non-zero vector of the supercell lattice.
fn shortest_vector(supercell: &Supercell, reach: [f64; 3]) -> Result<f64> {
    let mut best = supercell
        .lattice
        .iter()
        .map(|row| length(*row))
        .fold(f64::INFINITY, f64::min);
    // A vector no longer than the shortest basis vector has integer
    // coordinates within `best · reach` of zero.
    let mut span = [0_i32; 3];
    for i in 0..3 {
        span[i] = search_span(best * reach[i])?;
    }
    for n0 in -span[0]..=span[0] {
        for n1 in -span[1]..=span[1] {
            for n2 in -span[2]..=span[2] {
                if (n0, n1, n2) != (0, 0, 0) {
                    let point = [f64::from(n0), f64::from(n1), f64::from(n2)];
                    best = best.min(length(row_times(point, &supercell.lattice)));
                }
            }
        }
    }
    Ok(best)
}

/// The integer search range covering a fractional bound, or the refusal of a
/// supercell that would need more than [`MAX_IMAGE_SEARCH`].
fn search_span(bound: f64) -> Result<i32> {
    let bound = bound.ceil();
    if bound.is_nan() || bound > f64::from(MAX_IMAGE_SEARCH) {
        return Err(QError::InvalidInput {
            field: "phonons.supercell".into(),
            message: format!(
                "the nearest image of an atom pair may lie more than {MAX_IMAGE_SEARCH} \
                 supercell vectors away: the supercell is too skewed or too thin; reduce it"
            ),
        });
    }
    // Bounded above by the check just made, and non-negative.
    #[allow(clippy::cast_possible_truncation)]
    let span = bound as i32;
    Ok(span)
}

struct Nearest {
    /// Supercell vectors, as integer combinations, added to the separation.
    shifts: Vec<[i32; 3]>,
    distance: f64,
}

fn nearest(
    supercell: &Supercell,
    to_fractional: &Mat3,
    reach: [f64; 3],
    separation: [f64; 3],
) -> Result<Nearest> {
    let fractional = row_times(separation, to_fractional);
    let rounded = fractional.map(f64::round);
    let reduced = [0, 1, 2].map(|i| fractional[i] - rounded[i]);
    let start = length(row_times(reduced, &supercell.lattice));
    // An image no farther than the reduced one has fractional components
    // within `start · reach` of zero, so its integer part is within that plus
    // the half the reduction left.
    let mut span = [0_i32; 3];
    for i in 0..3 {
        span[i] = search_span(start * reach[i] + 0.5)?;
    }
    let mut candidates = Vec::new();
    let mut best = f64::INFINITY;
    for n0 in -span[0]..=span[0] {
        for n1 in -span[1]..=span[1] {
            for n2 in -span[2]..=span[2] {
                let shift = [n0, n1, n2];
                let point = [0, 1, 2].map(|i| reduced[i] + f64::from(shift[i]));
                let distance = length(row_times(point, &supercell.lattice));
                if distance <= best + IMAGE_TOLERANCE {
                    best = best.min(distance);
                    candidates.push((shift, distance));
                }
            }
        }
    }
    // The reduction subtracted `rounded` supercell vectors already.
    #[allow(clippy::cast_possible_truncation)]
    let base = rounded.map(|x| x as i32);
    let shifts = candidates
        .into_iter()
        .filter(|(_, distance)| *distance <= best + IMAGE_TOLERANCE)
        .map(|(shift, _)| [0, 1, 2].map(|i| shift[i] - base[i]))
        .collect();
    Ok(Nearest {
        shifts,
        distance: best,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cell::Crystal;

    fn cubic(repeats: [u32; 3]) -> Supercell {
        let crystal = Crystal {
            lattice: [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]],
            fractional: vec![[0.0, 0.0, 0.0]],
            species: vec![0],
        };
        Supercell::diagonal(&crystal, repeats).expect("supercell")
    }

    /// In a 2 × 2 × 2 cubic supercell the neighbour along one axis is as near
    /// one way as the other, the face diagonal has four nearest images and the
    /// body diagonal eight; in a 3 × 3 × 3 one every pair has a single image.
    #[test]
    fn boundary_pairs_are_shared_among_their_equivalent_images() {
        let even = cubic([2, 2, 2]);
        let images = Images::new(&even).expect("images");
        for (other, image) in even.images.iter().enumerate() {
            let on_boundary: u32 = image.translation.iter().map(|l| u32::from(*l == 1)).sum();
            assert_eq!(images.of(0, other).len(), 1 << on_boundary);
            let expected = 3.0 * f64::from(on_boundary).sqrt();
            assert!((images.distance(0, other) - expected).abs() < 1e-12);
            // Every listed translation is the pair's own modulo the supercell,
            // and is at the nearest distance.
            for translation in images.of(0, other) {
                assert_eq!(even.cell_of(*translation), image.cell);
                let length = 3.0
                    * translation
                        .iter()
                        .map(|l| f64::from(l * l))
                        .sum::<f64>()
                        .sqrt();
                assert!((length - expected).abs() < 1e-12);
            }
        }

        let odd = cubic([3, 3, 3]);
        let images = Images::new(&odd).expect("images");
        for other in 0..odd.atoms() {
            let list = images.of(0, other);
            assert_eq!(list.len(), 1);
            assert!(list[0].iter().all(|l| (-1..=1).contains(l)));
        }
    }

    /// A thin supercell — one cell wide along a long axis beside two short
    /// ones — still finds the nearest image, many supercell vectors away in
    /// integer terms.
    #[test]
    fn a_skewed_supercell_still_finds_the_nearest_image() {
        let crystal = Crystal {
            lattice: [[1.0, 0.0, 0.0], [7.3, 1.0, 0.0], [0.0, 0.0, 1.0]],
            fractional: vec![[0.0, 0.0, 0.0], [0.5, 0.25, 0.25]],
            species: vec![0, 0],
        };
        let supercell = Supercell::diagonal(&crystal, [1, 1, 1]).expect("supercell");
        let images = Images::new(&supercell).expect("images");
        // The second atom sits at (2.325, 0.25, 0.25); subtracting two of the
        // first vector brings it to (0.325, 0.25, 0.25), and no combination
        // with the long second vector comes nearer.
        let list = images.of(0, 1);
        assert_eq!(list, &[[-2, 0, 0]]);
        let expected = (0.325_f64 * 0.325 + 0.125).sqrt();
        assert!((images.distance(0, 1) - expected).abs() < 1e-12);
    }
}
