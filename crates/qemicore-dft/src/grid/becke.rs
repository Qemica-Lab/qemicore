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

/// Reusable buffers for [`Partition::weight_derivatives_with`].
#[derive(Debug)]
pub struct DerivativeScratch {
    /// `|r − R_i|`.
    distances: Vec<f64>,
    /// `(r − R_i) / |r − R_i|`.
    units: Vec<[f64; 3]>,
    /// `P_i = Π_{j≠i} s(ν_ij)`.
    cells: Vec<f64>,
    /// `μ_ij`, row-major.
    mu: Vec<f64>,
    /// `ds(ν_ij)/dμ_ij`, row-major.
    slope: Vec<f64>,
    /// `s(ν_ij)`, row-major.
    switch: Vec<f64>,
    /// `Π_{k≠i,j} s(ν_ik)`: row `i`'s product without its factor `j`.
    others: Vec<f64>,
}

impl DerivativeScratch {
    /// Buffers for a partition over `n` centres.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            distances: vec![0.0; n],
            units: vec![[0.0; 3]; n],
            cells: vec![1.0; n],
            mu: vec![0.0; n * n],
            slope: vec![0.0; n * n],
            switch: vec![1.0; n * n],
            others: vec![0.0; n * n],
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
    /// Allocating form of [`Self::weight_derivatives_with`]. Returns the
    /// weight (bit-identical to [`Self::weight_with`]) and `∂w/∂R_B` per atom.
    #[must_use]
    pub fn weight_derivatives(&self, owner: usize, point: Point) -> (f64, Vec<[f64; 3]>) {
        let mut scratch = DerivativeScratch::new(self.n);
        let mut out = vec![[0.0; 3]; self.n];
        let value = self.weight_derivatives_with(owner, point, &mut scratch, &mut out);
        (value, out)
    }

    /// As [`Self::weight_derivatives`], into caller-owned `out` (one row per
    /// centre) with caller-owned scratch.
    ///
    /// Closed form, `O(N²)` per point for all `3N` derivatives. With
    /// `w = P_owner / Σ_i P_i`, `P_i = Π_{j≠i} s(ν_ij)` and
    /// `ν = μ + a(1 − μ²)`, `μ_ij = (r_i − r_j)/R_ij`, a nucleus `B` held
    /// against a fixed point reaches row `i ≠ B` through its one factor
    /// `s(ν_iB)` and row `B` through every factor:
    ///
    /// ```text
    /// ∂P_i/∂R_B = [Π_{k≠i,B} s_ik] s'_iB ∂μ_iB/∂R_B                (i ≠ B)
    /// ∂P_B/∂R_B = Σ_{j≠B} [Π_{k≠B,j} s_Bk] s'_Bj ∂μ_Bj/∂R_B
    /// ∂μ_iB/∂R_B =  u_B/R_iB − μ_iB (R_B − R_i)/R_iB²
    /// ∂μ_Bj/∂R_B = −u_B/R_Bj − μ_Bj (R_B − R_j)/R_Bj²,   u_B = (r − R_B)/r_B
    /// ```
    ///
    /// with `s' = ds/dμ`. The products leave a factor out by prefix and
    /// suffix products rather than by dividing, so a switch that has reached
    /// zero costs nothing. The point rides on its owner, and the weight does
    /// not change under a translation of everything, so the owner's row is
    /// minus the sum of the others. (Weight derivatives of the Becke scheme
    /// were first given by B. G. Johnson, P. M. W. Gill and J. A. Pople,
    /// J. Chem. Phys. 98, 5612 (1993); the form here is derived above and
    /// tested against the dual-number route, not transcribed.)
    ///
    /// This replaces `3N` dual-number evaluations of the whole partition per
    /// point, each of which also re-derived the `N²` inter-centre distances:
    /// `O(N³)` per point for the same numbers. The dual route stays as the
    /// test's independent reference.
    ///
    /// # Panics
    /// If `out` or `scratch` is not sized for this partition's centres.
    #[allow(
        clippy::too_many_lines,
        reason = "one pass over the pair table and one over the nuclei, following the formula"
    )]
    pub fn weight_derivatives_with(
        &self,
        owner: usize,
        point: Point,
        scratch: &mut DerivativeScratch,
        out: &mut [[f64; 3]],
    ) -> f64 {
        let n = self.n;
        assert!(
            out.len() == n && scratch.distances.len() == n,
            "weight derivatives: buffers sized for another partition"
        );
        out.fill([0.0; 3]);
        if n == 1 {
            return 1.0;
        }
        // At a nucleus the distance has a cusp, but the thrice-smoothed
        // partition is flat to first order there (as `Direction::weight`).
        if let Some(atom) = self.centers.iter().position(|c| *c == point) {
            return if atom == owner { 1.0 } else { 0.0 };
        }
        let xyz = [point.x, point.y, point.z];
        let DerivativeScratch {
            distances,
            units,
            cells,
            mu: mus,
            slope,
            switch,
            others,
        } = scratch;
        for ((slot, unit), c) in distances
            .iter_mut()
            .zip(units.iter_mut())
            .zip(&self.centers)
        {
            // The distance exactly as `partition_weight` forms it, so the
            // value below keeps its bits.
            let d = distance_generic([c.x, c.y, c.z], xyz);
            *slot = d;
            *unit = if d > 0.0 {
                [(xyz[0] - c.x) / d, (xyz[1] - c.y) / d, (xyz[2] - c.z) / d]
            } else {
                [0.0; 3]
            };
        }
        cells.fill(1.0);
        for i in 0..n {
            // Forward: the cell is built by the multiplications
            // `partition_weight` makes, in its order, and each pair keeps the
            // product of the factors before it.
            for j in 0..n {
                if i == j {
                    mus[i * n + j] = 0.0;
                    slope[i * n + j] = 0.0;
                    switch[i * n + j] = 1.0;
                    others[i * n + j] = 1.0;
                    continue;
                }
                let mu = (distances[i] - distances[j]) * self.inverse_distance[i * n + j];
                let a = self.adjustment[i * n + j];
                let nu = a.mul_add(1.0 - mu * mu, mu);
                let (s, ds_dnu) = cutoff_with_slope(nu);
                mus[i * n + j] = mu;
                slope[i * n + j] = ds_dnu * (1.0 - 2.0 * a * mu);
                switch[i * n + j] = s;
                others[i * n + j] = cells[i];
                cells[i] *= s;
            }
            // Backward: multiply in the product of the factors after it.
            let mut after = 1.0;
            for j in (0..n).rev() {
                if i == j {
                    continue;
                }
                others[i * n + j] *= after;
                after *= switch[i * n + j];
            }
        }
        let mut total = 0.0;
        for cell in cells.iter() {
            total += *cell;
        }
        if total <= 0.0 {
            return 1.0 / n as f64;
        }
        let value = cells[owner] / total;

        let mut owner_row = [0.0; 3];
        for b in 0..n {
            if b == owner {
                continue;
            }
            let center = self.centers[b];
            let unit = units[b];
            // Σ_i ∂P_i/∂R_B, and the owner's own term apart.
            let mut all = [0.0; 3];
            let mut own = [0.0; 3];
            for i in 0..n {
                if i == b {
                    continue;
                }
                let other = self.centers[i];
                let separation = [center.x - other.x, center.y - other.y, center.z - other.z];
                let inverse = self.inverse_distance[i * n + b];
                // Row `i` through its factor `B`.
                let through = others[i * n + b] * slope[i * n + b];
                let mu = mus[i * n + b];
                // Row `B` through its factor `i`: `μ_Bi`, with the pair's own
                // adjustment, and the same separation and distance.
                let back = others[b * n + i] * slope[b * n + i];
                let mu_back = mus[b * n + i];
                for axis in 0..3 {
                    let along = separation[axis] * inverse * inverse;
                    let d_mu = unit[axis] * inverse - mu * along;
                    let d_mu_back = -unit[axis] * inverse - mu_back * along;
                    let term = through * d_mu;
                    all[axis] += term + back * d_mu_back;
                    if i == owner {
                        own[axis] = term;
                    }
                }
            }
            for axis in 0..3 {
                let derivative = (own[axis] - value * all[axis]) / total;
                out[b][axis] = derivative;
                owner_row[axis] -= derivative;
            }
        }
        out[owner] = owner_row;
        value
    }

    /// The same weight and derivatives by forward-mode dual numbers: one
    /// seeded evaluation of the partition's own arithmetic per coordinate,
    /// `3N` in all, with the inter-centre distances re-derived from the seeded
    /// centres. Independent of the closed form above, which the tests hold to
    /// it; too slow for a quadrature (`O(N³)` per point).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn weight_derivatives_by_duals(
        &self,
        owner: usize,
        point: Point,
    ) -> (f64, Vec<[f64; 3]>) {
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

/// [`cutoff_generic`] over `f64` with `ds/dν`, the value by the same
/// operations in the same order so it keeps the bits of the plain switch.
fn cutoff_with_slope(nu: f64) -> (f64, f64) {
    let mut x = nu;
    let mut slope = 1.0;
    for _ in 0..SMOOTHING_PASSES {
        slope *= 1.5 - 1.5 * x * x;
        x = 1.5 * x - 0.5 * x * x * x;
    }
    (0.5 * (1.0 - x), -0.5 * slope)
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

    /// The closed-form derivatives against the dual-number route they
    /// replaced, which differentiates the partition's own arithmetic: unlike
    /// atoms (so the size adjustment is live), points in the bonding region,
    /// near a nucleus, behind an atom and far outside, every owner. The value
    /// keeps the bits of the plain weight, and the rows sum to nothing, since
    /// a translation of the whole molecule does not change a weight.
    #[test]
    fn the_closed_form_derivatives_are_the_dual_ones() {
        let mol = Molecule::new(
            vec![
                Atom::new("C", Point::bohr(0.1, -0.2, 0.3)).expect("C"),
                Atom::new("O", Point::bohr(2.2, 0.4, -0.1)).expect("O"),
                Atom::new("H", Point::bohr(-1.1, 1.6, 0.5)).expect("H"),
                Atom::new("N", Point::bohr(-0.9, -2.3, -1.2)).expect("N"),
                Atom::new("S", Point::bohr(1.4, -1.9, 3.1)).expect("S"),
                Atom::new("H", Point::bohr(3.3, 2.0, 1.0)).expect("H"),
            ],
            0,
            2,
        )
        .expect("molecule");
        let partition = Partition::new(&mol);
        let n = mol.atoms.len();
        let points = [
            Point::bohr(1.1, 0.1, 0.1),
            Point::bohr(0.11, -0.19, 0.31),
            Point::bohr(-0.4, 0.6, 0.4),
            Point::bohr(2.9, 1.3, 0.5),
            Point::bohr(0.3, -1.8, 1.4),
            Point::bohr(-3.0, -4.0, -2.5),
            Point::bohr(40.0, -35.0, 22.0),
        ];
        let mut scratch = DerivativeScratch::new(n);
        let mut closed = vec![[0.0; 3]; n];
        let mut largest = 0.0_f64;
        for point in points {
            for owner in 0..n {
                let value =
                    partition.weight_derivatives_with(owner, point, &mut scratch, &mut closed);
                let (dual_value, dual) = partition.weight_derivatives_by_duals(owner, point);
                assert_eq!(value.to_bits(), partition.weight(owner, point).to_bits());
                assert_eq!(value.to_bits(), dual_value.to_bits());
                for axis in 0..3 {
                    let mut sum = 0.0;
                    for atom in 0..n {
                        let (got, want) = (closed[atom][axis], dual[atom][axis]);
                        assert!(
                            (got - want).abs() <= 1e-13 * (1.0 + want.abs()),
                            "owner {owner} atom {atom} axis {axis} at {point:?}: \
                             closed {got} vs dual {want}"
                        );
                        largest = largest.max(want.abs());
                        sum += got;
                    }
                    assert!(sum.abs() < 1e-13, "rows sum to {sum}");
                }
            }
        }
        assert!(largest > 1e-2, "the points sit where the partition varies");
        // One centre: the weight is one everywhere and nothing moves it.
        let atom = Molecule::new(
            vec![Atom::new("Ne", Point::bohr(0.0, 0.0, 0.0)).expect("Ne")],
            0,
            1,
        )
        .expect("atom");
        let (value, rows) = Partition::new(&atom).weight_derivatives(0, Point::bohr(0.3, 0.2, 0.1));
        assert_eq!((value, rows), (1.0, vec![[0.0; 3]]));
        // At a nucleus the partition is flat: no derivative, and no NaN.
        let (value, rows) = partition.weight_derivatives(1, mol.atoms[1].position);
        assert_eq!(value.to_bits(), 1.0_f64.to_bits());
        assert!(rows.iter().all(|row| row.iter().all(|x| *x == 0.0)));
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
