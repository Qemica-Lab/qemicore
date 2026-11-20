//! Becke's fuzzy-Voronoi partition of molecular space.
//!
//! Atom-centred grids overlap: every atom's grid covers the whole molecule, so
//! summing them naively counts the bonding region several times. Becke's scheme
//! hands each grid point a weight per atom, summing to one everywhere, which
//! turns one molecular integral into a sum of atomic ones with no double
//! counting and no discontinuities.
//!
//! The cell function is the confocal-elliptical coordinate
//! `μ_ij = (r_i − r_j) / R_ij`, smoothed by iterating `f(x) = (3x − x³)/2` three
//! times. Three is Becke's own recommendation: each pass flattens the switch
//! further at the cell boundary, and past three the profile is so flat that
//! quadrature accuracy stops improving while the partition starts to look like a
//! hard Voronoi cell again.
//!
//! Atomic sizes are adjusted so the boundary between unlike atoms sits nearer
//! the smaller one — without it, a hydrogen bonded to oxygen is assigned a cell
//! far larger than its density, and its radial grid then has to cover a region
//! it was never scaled for.

use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dual::{Dual, Real};

pub mod mixed;

/// Smoothing passes of the Becke cell function.
const SMOOTHING_PASSES: usize = 3;

/// Bragg–Slater atomic radii in Bohr, for elements 1–86.
///
/// Slater's 1964 values, the set Becke used. Hydrogen is the documented
/// exception: Becke recommends `0.35 Å` rather than the tabulated value, and
/// that is what appears here.
///
/// **H–Ar** are the Bohr values this table has always held, unchanged so that
/// no existing grid moves. Their conversions were rounded by hand and are not
/// uniform: most sit within `2e-6` Bohr of `Å × BOHR_PER_ANGSTROM`, but Li is
/// `1.1e-4` Bohr large and B `5.4e-5` Bohr small. A radius only places the
/// Becke cell boundary and the pruning bands, so the deviation changes which
/// points exist, not what the quadrature converges to.
///
/// **K–Kr** (added 2026-10-20) are written in Å and converted exactly. K–Br
/// are Slater's (J. C. Slater, J. Chem. Phys. 41, 3199 (1964),
/// doi:10.1063/1.1725697), read from PySCF's `pyscf/data/radii.py` `BRAGG`
/// table (Apache-2.0, which cites the same paper) and cross-checked value by
/// value against the "empirical" column of Wikipedia's atomic-radii data
/// page, which also cites Slater 1964; the two agree for every element.
/// Slater gives no noble gas. Ne and Ar here are Clementi, Raimondi and
/// Reinhardt's calculated radii (J. Chem. Phys. 47, 1300 (1967),
/// doi:10.1063/1.1712084; 0.38 and 0.71 Å), so krypton takes the same
/// table's 0.88 Å, read from the "calculated" column of the same data page.
/// PySCF uses 1.90 Å for Kr (and 1.40, 1.50, 1.80 Å for He, Ne, Ar); this
/// table keeps its own noble-gas convention.
///
/// **Rb–Rn** (added 2026-10-25) are written in Å and converted exactly, by
/// the same rule: Slater 1964 wherever Slater gives a value (every element
/// but Xe, At and Rn, the lanthanides included), read from PySCF's `BRAGG`
/// and cross-checked value by value against the data page's "empirical"
/// column (read 2026-10-25), which agree for all 47; Xe, At and Rn, which
/// Slater omits, take Clementi 1967's calculated 1.08, 1.27 and 1.20 Å from
/// the "calculated" column. PySCF has 2.10 Å for Xe and Rn and 1.45 Å for At.
/// Rb–La and Hf–Rn are admitted ([`super::REVIEWED_ELEMENTS`], since
/// 2026-10-26, with valence Kohn–Sham on the def2 ECP validated against
/// PySCF); the lanthanide rows Ce–Lu are tabulated but not admitted.
const BRAGG_SLATER_BOHR: [f64; 87] = [
    0.0,                      // (no element zero)
    0.661_404_5,              // H  0.35 Å
    0.529_123_6,              // He 0.28
    2.740_211_9,              // Li 1.45
    1.984_213_5,              // Be 1.05
    1.606_213_2,              // B  0.85
    1.322_809_0,              // C  0.70
    1.228_322_9,              // N  0.65
    1.133_836_3,              // O  0.60
    0.944_863_6,              // F  0.50
    0.718_096_3,              // Ne 0.38
    3.401_508_9,              // Na 1.80
    2.834_590_7,              // Mg 1.50
    2.362_159_0,              // Al 1.25
    2.078_699_9,              // Si 1.10
    1.889_727_1,              // P  1.00
    1.889_727_1,              // S  1.00
    1.889_727_1,              // Cl 1.00
    1.341_706_2,              // Ar 0.71
    2.20 * BOHR_PER_ANGSTROM, // K
    1.80 * BOHR_PER_ANGSTROM, // Ca
    1.60 * BOHR_PER_ANGSTROM, // Sc
    1.40 * BOHR_PER_ANGSTROM, // Ti
    1.35 * BOHR_PER_ANGSTROM, // V
    1.40 * BOHR_PER_ANGSTROM, // Cr
    1.40 * BOHR_PER_ANGSTROM, // Mn
    1.40 * BOHR_PER_ANGSTROM, // Fe
    1.35 * BOHR_PER_ANGSTROM, // Co
    1.35 * BOHR_PER_ANGSTROM, // Ni
    1.35 * BOHR_PER_ANGSTROM, // Cu
    1.35 * BOHR_PER_ANGSTROM, // Zn
    1.30 * BOHR_PER_ANGSTROM, // Ga
    1.25 * BOHR_PER_ANGSTROM, // Ge
    1.15 * BOHR_PER_ANGSTROM, // As
    1.15 * BOHR_PER_ANGSTROM, // Se
    1.15 * BOHR_PER_ANGSTROM, // Br
    0.88 * BOHR_PER_ANGSTROM, // Kr (Clementi 1967, as Ne and Ar)
    2.35 * BOHR_PER_ANGSTROM, // Rb
    2.00 * BOHR_PER_ANGSTROM, // Sr
    1.80 * BOHR_PER_ANGSTROM, // Y
    1.55 * BOHR_PER_ANGSTROM, // Zr
    1.45 * BOHR_PER_ANGSTROM, // Nb
    1.45 * BOHR_PER_ANGSTROM, // Mo
    1.35 * BOHR_PER_ANGSTROM, // Tc
    1.30 * BOHR_PER_ANGSTROM, // Ru
    1.35 * BOHR_PER_ANGSTROM, // Rh
    1.40 * BOHR_PER_ANGSTROM, // Pd
    1.60 * BOHR_PER_ANGSTROM, // Ag
    1.55 * BOHR_PER_ANGSTROM, // Cd
    1.55 * BOHR_PER_ANGSTROM, // In
    1.45 * BOHR_PER_ANGSTROM, // Sn
    1.45 * BOHR_PER_ANGSTROM, // Sb
    1.40 * BOHR_PER_ANGSTROM, // Te
    1.40 * BOHR_PER_ANGSTROM, // I
    1.08 * BOHR_PER_ANGSTROM, // Xe (Clementi 1967, as Ne, Ar, Kr)
    2.60 * BOHR_PER_ANGSTROM, // Cs
    2.15 * BOHR_PER_ANGSTROM, // Ba
    1.95 * BOHR_PER_ANGSTROM, // La
    1.85 * BOHR_PER_ANGSTROM, // Ce
    1.85 * BOHR_PER_ANGSTROM, // Pr
    1.85 * BOHR_PER_ANGSTROM, // Nd
    1.85 * BOHR_PER_ANGSTROM, // Pm
    1.85 * BOHR_PER_ANGSTROM, // Sm
    1.85 * BOHR_PER_ANGSTROM, // Eu
    1.80 * BOHR_PER_ANGSTROM, // Gd
    1.75 * BOHR_PER_ANGSTROM, // Tb
    1.75 * BOHR_PER_ANGSTROM, // Dy
    1.75 * BOHR_PER_ANGSTROM, // Ho
    1.75 * BOHR_PER_ANGSTROM, // Er
    1.75 * BOHR_PER_ANGSTROM, // Tm
    1.75 * BOHR_PER_ANGSTROM, // Yb
    1.75 * BOHR_PER_ANGSTROM, // Lu
    1.55 * BOHR_PER_ANGSTROM, // Hf
    1.45 * BOHR_PER_ANGSTROM, // Ta
    1.35 * BOHR_PER_ANGSTROM, // W
    1.35 * BOHR_PER_ANGSTROM, // Re
    1.30 * BOHR_PER_ANGSTROM, // Os
    1.35 * BOHR_PER_ANGSTROM, // Ir
    1.35 * BOHR_PER_ANGSTROM, // Pt
    1.35 * BOHR_PER_ANGSTROM, // Au
    1.50 * BOHR_PER_ANGSTROM, // Hg
    1.90 * BOHR_PER_ANGSTROM, // Tl
    1.80 * BOHR_PER_ANGSTROM, // Pb
    1.60 * BOHR_PER_ANGSTROM, // Bi
    1.90 * BOHR_PER_ANGSTROM, // Po
    1.27 * BOHR_PER_ANGSTROM, // At (Clementi 1967: Slater gives none)
    1.20 * BOHR_PER_ANGSTROM, // Rn (Clementi 1967)
];

/// Radius used for elements outside the table.
const DEFAULT_RADIUS_BOHR: f64 = 2.267_672_5; // 1.20 Å

/// Bragg–Slater radius for `z`, in Bohr.
#[must_use]
pub fn bragg_slater(z: u32) -> f64 {
    BRAGG_SLATER_BOHR
        .get(z as usize)
        .copied()
        .filter(|r| *r > 0.0)
        .unwrap_or(DEFAULT_RADIUS_BOHR)
}

/// Precomputed geometry for the partition.
///
/// Inter-atomic distances and size-adjustment parameters do not change from
/// point to point, and there are `O(n²)` of them against `O(points × n²)` uses.
#[derive(Debug, Clone)]
pub struct Partition {
    centers: Vec<Point>,
    /// `1 / R_ij`, row-major.
    inverse_distance: Vec<f64>,
    /// Size-adjustment `a_ij`, row-major.
    adjustment: Vec<f64>,
    n: usize,
}

/// Reusable buffers for [`Partition::weight_with`].
#[derive(Debug)]
pub struct PartitionScratch {
    distances: Vec<f64>,
    cells: Vec<f64>,
}

impl PartitionScratch {
    /// Buffers for a partition over `n` centres.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            distances: vec![0.0; n],
            cells: vec![1.0; n],
        }
    }
}

impl Partition {
    /// Ordered immutable nuclear centres, in Bohr.
    #[must_use]
    pub fn centers(&self) -> &[Point] {
        &self.centers
    }

    pub(crate) fn storage_bytes(&self) -> u64 {
        (self.centers.capacity() * std::mem::size_of::<Point>()
            + (self.inverse_distance.capacity() + self.adjustment.capacity()) * 8) as u64
    }

    /// Build the partition for a molecule.
    #[must_use]
    pub fn new(mol: &Molecule) -> Self {
        let centers: Vec<Point> = mol.atoms.iter().map(|a| a.position).collect();
        let n = centers.len();
        let mut inverse_distance = vec![0.0; n * n];
        let mut adjustment = vec![0.0; n * n];

        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = distance(centers[i], centers[j]);
                inverse_distance[i * n + j] = if d > 0.0 { 1.0 / d } else { 0.0 };
                adjustment[i * n + j] =
                    size_adjustment(bragg_slater(mol.atoms[i].z), bragg_slater(mol.atoms[j].z));
            }
        }
        Self {
            centers,
            inverse_distance,
            adjustment,
            n,
        }
    }

    /// Weight of atom `owner` at `point`.
    ///
    /// Returns a value in `[0, 1]`; summed over all atoms it is exactly one.
    #[must_use]
    pub fn weight(&self, owner: usize, point: Point) -> f64 {
        let mut scratch = PartitionScratch::new(self.n);
        self.weight_with(owner, point, &mut scratch)
    }

    /// As [`Partition::weight`], reusing caller-owned scratch.
    ///
    /// The grid builder calls this once per candidate point — hundreds of
    /// thousands of times — and the allocating form put two fresh `Vec`s on
    /// the allocator for each. Both buffers are fully overwritten before they
    /// are read, so reuse cannot leak one point's values into the next.
    pub fn weight_with(&self, owner: usize, point: Point, scratch: &mut PartitionScratch) -> f64 {
        if self.n == 1 {
            return 1.0;
        }
        let centers: Vec<[f64; 3]> = self.centers.iter().map(|c| [c.x, c.y, c.z]).collect();
        partition_weight(
            &centers,
            &self.inverse_distance,
            &self.adjustment,
            owner,
            [point.x, point.y, point.z],
            &mut scratch.distances,
            &mut scratch.cells,
        )
    }

    /// All atomic weights at one point, reusing scratch for the same number
    /// of centres. Uses exactly the single-owner arithmetic, once per point.
    /// The returned slice is overwritten on the next scratch use.
    /// # Errors
    /// Refuses empty partitions, incompatible scratch and nonfinite points.
    pub fn weights_with<'a>(
        &self,
        point: Point,
        scratch: &'a mut PartitionScratch,
    ) -> qemicore_common::Result<&'a [f64]> {
        if self.n == 0
            || scratch.cells.len() != self.n
            || scratch.distances.len() != self.n
            || ![point.x, point.y, point.z].iter().all(|x| x.is_finite())
        {
            return Err(qemicore_common::QError::InvalidInput {
                field: "becke.partition".into(),
                message: "requires nonempty partition, matching scratch and finite point".into(),
            });
        }
        if self.n == 1 {
            scratch.cells[0] = 1.0;
        } else {
            // weight_with fills all raw cells; keep its established reduction
            // order so existing grid weights and derivatives remain unchanged.
            let _ = self.weight_with(0, point, scratch);
            let mut total = 0.0;
            for cell in &scratch.cells {
                total += *cell;
            }
            for cell in &mut scratch.cells {
                *cell = if total > 0.0 {
                    *cell / total
                } else {
                    1.0 / self.n as f64
                };
            }
        }
        Ok(&scratch.cells)
    }

    /// The partition weight and its derivative with respect to every nuclear
    /// coordinate, for a point that moves with `owner`.
    ///
    /// Forward mode by dual numbers: one seeded evaluation of the same
    /// arithmetic per coordinate, `3N` in all. The point translates with its
    /// owner, so the owner's seed also moves the point; the inter-centre
    /// distances are re-derived from the seeded centres rather than read
    /// from the table, which is where their derivative lives. Returns the
    /// weight (bit-identical to [`Self::weight_with`]) and `∂w/∂R_B` per atom.
    #[must_use]
    pub fn weight_derivatives(&self, owner: usize, point: Point) -> (f64, Vec<[f64; 3]>) {
        let n = self.n;
        if n == 1 {
            return (1.0, vec![[0.0; 3]]);
        }
        let mut distances = vec![Dual::constant(0.0); n];
        let mut cells = vec![Dual::constant(0.0); n];
        let mut inverse = vec![Dual::constant(0.0); n * n];
        let mut out = vec![[0.0; 3]; n];
        let mut value = 0.0;
        for (seed_atom, seeded) in out.iter_mut().enumerate() {
            for axis in 0..3 {
                let centers: Vec<[Dual; 3]> = self
                    .centers
                    .iter()
                    .enumerate()
                    .map(|(atom, c)| {
                        let mut center = [
                            Dual::constant(c.x),
                            Dual::constant(c.y),
                            Dual::constant(c.z),
                        ];
                        if atom == seed_atom {
                            center[axis] = Dual::variable(center[axis].value);
                        }
                        center
                    })
                    .collect();
                let mut p = [
                    Dual::constant(point.x),
                    Dual::constant(point.y),
                    Dual::constant(point.z),
                ];
                if seed_atom == owner {
                    p[axis] = Dual::variable(p[axis].value);
                }
                for i in 0..n {
                    for j in 0..n {
                        inverse[i * n + j] = if i == j {
                            Dual::constant(0.0)
                        } else {
                            let d = distance_generic(centers[i], centers[j]);
                            if d.value > 0.0 {
                                Dual::constant(1.0) / d
                            } else {
                                Dual::constant(0.0)
                            }
                        };
                    }
                }
                let w = partition_weight(
                    &centers,
                    &inverse,
                    &self.adjustment,
                    owner,
                    p,
                    &mut distances,
                    &mut cells,
                );
                value = w.value;
                seeded[axis] = w.derivative;
            }
        }
        (value, out)
    }
}

/// A fixed nuclear direction, prepared once for all points of a quadrature.
/// Callers validate centres, ownership, displacement shape and workspace.
pub(crate) struct Direction<'a> {
    partition: &'a Partition,
    centers: Vec<[Dual; 3]>,
    inverse: Vec<Dual>,
}

impl<'a> Direction<'a> {
    pub(crate) fn new(partition: &'a Partition, displacements: &[[f64; 3]]) -> Self {
        let centers: Vec<[Dual; 3]> = partition
            .centers
            .iter()
            .zip(displacements)
            .map(|(p, u)| {
                let xyz = [p.x, p.y, p.z];
                std::array::from_fn(|a| Dual {
                    value: xyz[a],
                    derivative: u[a],
                })
            })
            .collect();
        let n = centers.len();
        let mut inverse = vec![Dual::constant(0.0); n * n];
        for i in 0..n {
            for j in 0..n {
                if i != j {
                    inverse[i * n + j] =
                        Dual::constant(1.0) / distance_generic(centers[i], centers[j]);
                }
            }
        }
        Self {
            partition,
            centers,
            inverse,
        }
    }

    pub(crate) fn weight(
        &self,
        owner: usize,
        point: Point,
        scratch: &mut DirectionScratch,
    ) -> Dual {
        if self.centers.len() == 1 {
            return Dual::constant(1.0);
        }
        // At a nucleus the distance norm has a cusp, but the thrice-smoothed
        // partition is flat to first order. Avoid differentiating sqrt(0).
        if let Some(atom) = self.partition.centers.iter().position(|c| *c == point) {
            return Dual::constant(if atom == owner { 1.0 } else { 0.0 });
        }
        let xyz = [point.x, point.y, point.z];
        let p = std::array::from_fn(|a| Dual {
            value: xyz[a],
            derivative: self.centers[owner][a].derivative,
        });
        partition_weight(
            &self.centers,
            &self.inverse,
            &self.partition.adjustment,
            owner,
            p,
            &mut scratch.distances,
            &mut scratch.cells,
        )
    }
}

pub(crate) struct DirectionScratch {
    distances: Vec<Dual>,
    cells: Vec<Dual>,
}

impl DirectionScratch {
    pub(crate) fn new(atoms: usize) -> Self {
        Self {
            distances: vec![Dual::constant(0.0); atoms],
            cells: vec![Dual::constant(0.0); atoms],
        }
    }
}

/// The Becke partition weight of `point` for `owner`, over any [`Real`]:
/// the fuzzy-Voronoi cell function of each centre, `Π_j s(ν_ij)` with the
/// size-adjusted `ν`, normalised over the centres. `inverse_distance` is
/// `1/|R_i − R_j|` (zero on the diagonal) in the same scalar, so a seeded
/// centre carries its derivative through it.
fn partition_weight<T: Real>(
    centers: &[[T; 3]],
    inverse_distance: &[T],
    adjustment: &[f64],
    owner: usize,
    point: [T; 3],
    distances: &mut [T],
    cells: &mut [T],
) -> T {
    let n = centers.len();
    for (slot, c) in distances.iter_mut().zip(centers.iter()) {
        *slot = distance_generic(*c, point);
    }
    cells.fill(T::ONE);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let mu = (distances[i] - distances[j]) * inverse_distance[i * n + j];
            let a = T::from_f64(adjustment[i * n + j]);
            let nu = a.mul_add(T::ONE - mu * mu, mu);
            cells[i] *= cutoff_generic(nu);
        }
    }
    let mut total = T::ZERO;
    for cell in cells.iter() {
        total += *cell;
    }
    if total > T::ZERO {
        cells[owner] / total
    } else {
        let count = n as f64;
        T::from_f64(1.0 / count)
    }
}

/// Becke's smoothed step, `f(f(f(ν)))` with `f(x) = 3x/2 − x³/2`, mapped to
/// `[0, 1]`.
fn cutoff_generic<T: Real>(nu: T) -> T {
    let mut x = nu;
    for _ in 0..SMOOTHING_PASSES {
        x = T::from_f64(1.5) * x - T::from_f64(0.5) * x * x * x;
    }
    T::from_f64(0.5) * (T::ONE - x)
}

fn distance_generic<T: Real>(a: [T; 3], b: [T; 3]) -> T {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt()
}

/// `a_ij` from the ratio of Bragg–Slater radii, clamped to Becke's `|a| ≤ 1/2`.
///
/// The clamp is not cosmetic: beyond `1/2` the map `μ → ν` stops being monotone,
/// and a non-monotone cell function can hand an atom a weight that rises again
/// past the boundary.
fn size_adjustment(radius_i: f64, radius_j: f64) -> f64 {
    let chi = radius_i / radius_j;
    let u = (chi - 1.0) / (chi + 1.0);
    let a = u / (u * u - 1.0);
    a.clamp(-0.5, 0.5)
}

fn distance(a: Point, b: Point) -> f64 {
    let (dx, dy, dz) = (a.x - b.x, a.y - b.y, a.z - b.z);
    dz.mul_add(dz, dx.mul_add(dx, dy * dy)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::Atom;

    #[test]
    fn all_owner_weights_match_single_owner_bits_and_reject_bad_scratch() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(0.2, 1.4, 1.1)).unwrap(),
                Atom::new("H", Point::bohr(0.2, -1.4, 1.1)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        let partition = Partition::new(&mol);
        let mut scratch = PartitionScratch::new(3);
        for point in [
            Point::bohr(0.0, 0.0, 0.0),
            Point::bohr(0.3, 0.4, 1.5),
            Point::bohr(100.0, -50.0, 75.0),
        ] {
            let weights = partition.weights_with(point, &mut scratch).unwrap();
            assert!((qemicore_tensor::reduce::sum(weights) - 1.0).abs() < 1e-14);
            for (i, w) in weights.iter().enumerate() {
                assert_eq!(w.to_bits(), partition.weight(i, point).to_bits());
            }
        }
        assert!(
            partition
                .weights_with(Point::bohr(0.0, 0.0, 0.0), &mut PartitionScratch::new(2))
                .is_err()
        );
        assert!(
            partition
                .weights_with(Point::bohr(f64::NAN, 0.0, 0.0), &mut scratch)
                .is_err()
        );
    }

    /// The dual-seeded derivatives of the partition weight against central
    /// differences of the same weight, moving each nucleus in turn — with the
    /// point riding along when its owner moves — and the value bit-identical
    /// to the plain evaluation.
    #[test]
    fn the_weight_derivatives_match_finite_differences() {
        let mol = water();
        let partition = Partition::new(&mol);
        let owner = 1;
        let point = Point::bohr(0.3, 0.9, 0.4);
        let (value, derivatives) = partition.weight_derivatives(owner, point);
        assert_eq!(value.to_bits(), partition.weight(owner, point).to_bits());
        let h = 1e-5;
        for (atom, row) in derivatives.iter().enumerate() {
            for (axis, &dual) in row.iter().enumerate() {
                let shifted = |sign: f64| {
                    let mut moved = mol.clone();
                    let position = &mut moved.atoms[atom].position;
                    let mut p = point;
                    match axis {
                        0 => position.x += sign * h,
                        1 => position.y += sign * h,
                        _ => position.z += sign * h,
                    }
                    if atom == owner {
                        match axis {
                            0 => p.x += sign * h,
                            1 => p.y += sign * h,
                            _ => p.z += sign * h,
                        }
                    }
                    Partition::new(&moved).weight(owner, p)
                };
                let numeric = (shifted(1.0) - shifted(-1.0)) / (2.0 * h);
                assert!(
                    (numeric - dual).abs() < 1e-8,
                    "atom {atom} axis {axis}: dual {dual} vs numeric {numeric}"
                );
            }
        }
        let largest = derivatives
            .iter()
            .flat_map(|d| d.iter())
            .fold(0.0_f64, |a, c| a.max(c.abs()));
        assert!(largest > 1e-3, "the point sits where the partition varies");
    }

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom::new("O", Point::angstrom(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::angstrom(0.0, 0.757, 0.587)).expect("H"),
                Atom::new("H", Point::angstrom(0.0, -0.757, 0.587)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule")
    }

    /// The property the whole scheme exists for: no region is counted twice and
    /// none is missed.
    #[test]
    fn weights_sum_to_one_everywhere() {
        let mol = water();
        let partition = Partition::new(&mol);
        let mut seed = 0.37_f64;
        for _ in 0..400 {
            // A deterministic sweep over a box containing the molecule and a
            // good deal of empty space around it.
            let mut next = || {
                seed = (seed * 7.13 + 0.11) % 1.0;
                12.0 * (seed - 0.5)
            };
            let p = Point::bohr(next(), next(), next());
            let total: f64 = (0..mol.atoms.len()).map(|i| partition.weight(i, p)).sum();
            assert!(
                (total - 1.0).abs() < 1e-13,
                "weights sum to {total} at ({}, {}, {})",
                p.x,
                p.y,
                p.z
            );
        }
    }

    /// At a nucleus, that atom owns essentially everything.
    #[test]
    fn an_atom_owns_its_own_nucleus() {
        let mol = water();
        let partition = Partition::new(&mol);
        for (i, atom) in mol.atoms.iter().enumerate() {
            let w = partition.weight(i, atom.position);
            assert!(w > 0.999, "atom {i} has weight {w} at its own nucleus");
        }
    }

    /// A lone atom owns everything, with no partition arithmetic at all.
    #[test]
    fn a_single_atom_owns_all_of_space() {
        let mol = Molecule::new(
            vec![Atom::new("Ne", Point::bohr(0.0, 0.0, 0.0)).expect("Ne")],
            0,
            1,
        )
        .expect("molecule");
        let partition = Partition::new(&mol);
        assert!((partition.weight(0, Point::bohr(3.0, -2.0, 1.0)) - 1.0).abs() < 1e-15);
    }

    /// Between two like atoms the boundary sits at the midpoint, by symmetry.
    #[test]
    fn like_atoms_split_the_bond_evenly() {
        let mol = Molecule::new(
            vec![
                Atom::new("N", Point::bohr(0.0, 0.0, -1.0)).expect("N"),
                Atom::new("N", Point::bohr(0.0, 0.0, 1.0)).expect("N"),
            ],
            0,
            1,
        )
        .expect("molecule");
        let partition = Partition::new(&mol);
        let middle = partition.weight(0, Point::bohr(0.0, 0.0, 0.0));
        assert!(
            (middle - 0.5).abs() < 1e-14,
            "the midpoint of a homonuclear bond has weight {middle}"
        );
    }

    /// And between unlike atoms it shifts toward the smaller one — the whole
    /// point of the size adjustment. At the midpoint of an O–H bond, oxygen must
    /// hold more than half.
    #[test]
    fn the_size_adjustment_favours_the_larger_atom() {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 0.0, 1.8)).expect("H"),
            ],
            0,
            2,
        )
        .expect("molecule");
        let partition = Partition::new(&mol);
        let oxygen = partition.weight(0, Point::bohr(0.0, 0.0, 0.9));
        assert!(
            oxygen > 0.55,
            "oxygen holds only {oxygen} at the midpoint of an O–H bond"
        );
    }

    /// Every element the grid admits has its own radius, never the fallback,
    /// and the fourth row reads back the Å values it was written in.
    #[test]
    fn every_reviewed_element_has_a_tabulated_radius() {
        for z in super::super::REVIEWED_ELEMENTS.into_iter().flatten() {
            let r = BRAGG_SLATER_BOHR[z as usize];
            assert!(r > 0.0, "Z = {z} has no Bragg-Slater radius");
        }
        assert_eq!(BRAGG_SLATER_BOHR.len(), 87);
        // Rb-Rn read back the Å values they were written in (Ce-Lu are
        // tabulated but not admitted).
        for (z, angstrom) in [
            (37, 2.35),
            (53, 1.40),
            (54, 1.08),
            (61, 1.85),
            (79, 1.35),
            (85, 1.27),
            (86, 1.20),
        ] {
            let back = bragg_slater(z) / BOHR_PER_ANGSTROM;
            assert!((back - angstrom).abs() < 1e-14, "Z = {z}: {back}");
        }
        assert!((37..=86).all(|z| BRAGG_SLATER_BOHR[z] > 0.0));
        // K-Kr, in Å: Slater 1964 for K-Br, Clementi 1967 for Kr.
        let fourth = [
            2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, 1.30, 1.25,
            1.15, 1.15, 1.15, 0.88,
        ];
        for (z, angstrom) in (19..=36).zip(fourth) {
            let back = bragg_slater(z) / BOHR_PER_ANGSTROM;
            assert!((back - angstrom).abs() < 1e-14, "Z = {z}: {back}");
        }
        // H-Ar did not move: the bits of three of them.
        assert_eq!(bragg_slater(1).to_bits(), 0.661_404_5_f64.to_bits());
        assert_eq!(bragg_slater(3).to_bits(), 2.740_211_9_f64.to_bits());
        assert_eq!(bragg_slater(18).to_bits(), 1.341_706_2_f64.to_bits());
    }

    /// The clamp must bind for a realistic pair, not just in principle.
    #[test]
    fn the_size_adjustment_is_clamped() {
        let a = size_adjustment(bragg_slater(11), bragg_slater(1));
        assert!(
            (a.abs() - 0.5).abs() < 1e-15,
            "Na/H gives {a}, so the clamp is not engaging"
        );
    }

    #[test]
    fn weights_stay_in_the_unit_interval() {
        let mol = water();
        let partition = Partition::new(&mol);
        for k in 0..200 {
            let t = f64::from(k) * 0.05 - 5.0;
            let p = Point::bohr(t, 0.5 * t, 1.0);
            for i in 0..mol.atoms.len() {
                let w = partition.weight(i, p);
                assert!((0.0..=1.0).contains(&w), "weight {w} out of range");
            }
        }
    }
}
