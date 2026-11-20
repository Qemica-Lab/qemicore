//! Numerical integration grids.
//!
//! An exchange-correlation functional is not an integral over Gaussians — it is
//! an integral of a nonlinear function *of* them, and no closed form exists. So
//! DFT integrates numerically, on a grid built to suit atomic densities: one
//! atom-centred grid per nucleus, each a radial rule times a spherical one,
//! stitched together by [`becke`]'s partition so the overlaps cancel exactly.
//!
//! The grid is the accuracy floor of every DFT number this crate produces, which
//! is why its pieces are tested against closed forms rather than against each
//! other, and why [`MolecularGrid`] can report the electron count it recovers.

pub mod becke;
pub mod lebedev;
pub mod quadrature;
pub mod radial;
pub mod sphere;

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::{Molecule, Point};

use becke::Partition;
use radial::RadialGrid;
use sphere::AngularGrid;

/// Elements the reviewed atomic-grid data cover: H–La and Hf–Rn
/// (Z 1–57, 72–86), every element some basis or basis/ECP pair reaches.
///
/// Three per-element numbers go into a grid, and each is reviewed for these
/// ranges: the Bragg–Slater radius that sizes the Becke partition and the
/// pruning regions ([`becke::bragg_slater`]), and the Mura–Knowles radial
/// scale ([`radial`]). Rb–La and Hf–Rn joined on 2026-10-26, when valence
/// Kohn–Sham with the def2 ECP was validated against PySCF on grids whose
/// convergence was measured for those atoms (the `def2-ecp-ks` fixtures).
/// An ECP atom's grid is the same radial × angular rule as an all-electron
/// one: the cube in the Mura–Knowles map still clusters shells at the
/// nucleus, where a pseudo-valence density is smooth, so the core region is
/// over- rather than under-resolved, and the valence shells, which carry
/// the exchange-correlation energy of an ECP atom, sit where the rule
/// already concentrates its points for any atom. PySCF builds ECP atoms'
/// grids the same way (`pyscf.dft.gen_grid`: the radial rule and Bragg radius
/// are keyed on the nuclear charge, not on the core). The lanthanides Ce–Lu
/// stay out: no basis/ECP pair in the registry reaches them (their def2 ECP
/// needs a g projector).
///
/// Every other caller that integrates on the molecular grid (the ECP
/// Kohn–Sham plans, the differential-overlap domains) refuses outside these
/// ranges through [`has_reviewed_atomic_data`], so the boundary moves in one
/// place. The Gaussian-cell quadrature keeps its own H–Kr bound.
pub const REVIEWED_ELEMENTS: [std::ops::RangeInclusive<u32>; 2] = [1..=57, 72..=86];

/// Whether the reviewed atomic-grid data cover element `z`.
#[must_use]
pub fn has_reviewed_atomic_data(z: u32) -> bool {
    REVIEWED_ELEMENTS.iter().any(|range| range.contains(&z))
}

/// Smallest atomic radius used to key the pruning regions, in Bohr.
///
/// Not a physical radius — a floor on the one used to decide where angular
/// resolution matters. See [`prune_degree`] for what happens without it.
const PRUNE_MIN_RADIUS: f64 = 1.5;

/// The d block, groups 3–12, within the reviewed elements: Sc–Zn, Y–Cd, La
/// and Hf–Hg. Their atoms keep the full angular degree inside half a Bragg
/// radius ([`prune_degree`]).
pub const D_BLOCK: [std::ops::RangeInclusive<u32>; 4] = [21..=30, 39..=48, 57..=57, 72..=80];

/// Whether element `z` is in the d block ([`D_BLOCK`]).
#[must_use]
pub fn is_d_block(z: u32) -> bool {
    D_BLOCK.iter().any(|range| range.contains(&z))
}

/// Becke share below which a grid point is dropped.
///
/// A point whose share of its own atom's cell is this small lies deep in
/// another atom's cell, where that atom's own grid integrates the function;
/// the point adds nothing but cost. The cut is on the share alone, a pure
/// number between zero and one that does not depend on how many points the
/// grid has, so refining the grid never drops more of the integrand.
///
/// Until 2026-10-26 the cut was on the product weight (radial × angular ×
/// share) at the same `1e-14`. That weight shrinks as the grid is refined, and
/// the smallest weights sit on the innermost shells of each atom, where the
/// density is largest: the cut removed a ball around every nucleus whose
/// radius grew with the grid. On all-electron HBr in SVWN the lost
/// exchange-correlation energy was 1.9e-6 Eh on the fine preset unpruned,
/// 1.1e-5 on (150, 59), 2.4e-5 on (300, 59) and 7.1e-5 Eh on (400, 89)
/// (3.2e-6 electrons inside 7.1e-4 Bohr of bromine), so the energy rose
/// away from PySCF's converged value as the grid grew. PySCF keeps every
/// point.
const PARTITION_CUTOFF: f64 = 1e-14;

/// How finely to integrate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridSettings {
    /// Radial shells per atom.
    pub radial: usize,
    /// Largest spherical-harmonic degree integrated exactly, on the shells that
    /// need it.
    pub angular_degree: u32,
    /// Whether to reduce the angular degree on shells that do not need the full
    /// one. See [`prune_degree`].
    pub prune: bool,
}

/// Angular degree for a shell at radius `r` around an atom of radius `bragg`.
///
/// Measured on water, the error of a molecular grid is almost entirely angular:
/// holding the angular degree at 17 and taking the radial rule from 35 to 130
/// points moved a test integral by nothing at all (it sat at `2.6e-6`), while
/// holding the radial rule at 60 and raising the degree from 11 to 35 moved it
/// from `5.8e-5` to `5.2e-9`. So angular resolution is the knob that matters and
/// radial points past a modest count are wasted.
///
/// But the full degree is not needed everywhere. Close to a nucleus the density
/// is nearly spherical about *that* nucleus, so low-order angular rules are
/// exact enough; far outside the molecule the density is small enough that its
/// angular structure cannot matter. Only the valence region — roughly one to two
/// atomic radii — carries angular structure from the other atoms and needs the
/// full rule.
///
/// The regions below are the usual ones. What matters is that the choice is a
/// function of `r / R_bragg` alone, so it is reproducible and independent of how
/// the molecule happens to be oriented.
///
/// Measured, on water at 60 radial points and degree 29, against the same grid
/// unpruned:
///
/// | | oxygen-centred | hydrogen-centred | tight | points |
/// |---|---|---|---|---|
/// | unpruned | 2.0e-8 | 2.3e-9 | 1.9e-8 | 80248 |
/// | pruned, no floor | 3.6e-8 | **6.6e-6** | 1.9e-8 | 30632 |
/// | pruned, 1.5 floor | 2.0e-8 | 2.4e-9 | 1.9e-8 | 31464 |
///
/// The middle row is why `PRUNE_MIN_RADIUS` exists. Hydrogen's Bragg radius is
/// 0.66 Bohr, so keying the regions on it alone puts the full-degree band inside
/// 2.6 Bohr — well short of where a hydrogen valence function still has weight —
/// and costs three orders of magnitude on exactly the atom least able to spare
/// them. Flooring the radius fixes it for 3% more points.
///
/// # A d-block atom's valence d shell is inside the inner bands
///
/// The inner bands assume that inside half a Bragg radius the density is
/// core-like and nearly spherical about its nucleus. A transition metal
/// breaks that: its Bragg radius is set by the diffuse s shell, while the
/// contracted valence d shell peaks well inside it (Fe 3d near 0.23 R,
/// Ag 4d near 0.33 R, Au 5d near 0.47 R), and in a molecule an open d shell
/// is anisotropic there. So a d-block atom ([`D_BLOCK`]) keeps the full
/// degree inside 0.5 R and is reduced only outside 4 R. Measured
/// (2026-11-05) on the LANL2DZ FeCl²⁺ sextet at a fixed PySCF B3LYP density,
/// against the same rule at (300, 101) unpruned:
///
/// | | B88 exchange | PBE exchange | points |
/// |---|---|---|---|
/// | fine, Fe pruned as a main-group atom | −5.5e-5 | −2.6e-5 | 63 794 |
/// | fine, unpruned | +3.2e-7 | +2.2e-7 | 158 562 |
/// | fine, d-block rule | +3.2e-7 | +2.2e-7 | 103 631 |
/// | medium, pruned as main group / d-block rule / unpruned | +1.8e-4 / −1.4e-5 / −1.4e-5 | | |
///
/// Unpruning only the band inside 0.25 R of Fe recovers the whole error;
/// chlorine's bands and the band between 0.25 and 0.5 R alone change
/// nothing. A closed or spherical d shell loses nothing to the old bands:
/// PySCF's energies on the regenerated grids of AgH, AuH, Ag, Fe³⁺ and Fe⁸⁺
/// moved by at most 2e-10 Eh (the `ecp-ks` fixtures), while FeCl²⁺ B3LYP
/// went from 3.4e-5 to 1.7e-8 Eh off the level-9 reference. So the rule
/// costs points on closed shells without changing their energies; it is
/// keyed on the element, not the occupation, because the grid is built
/// before there is a density.
#[must_use]
pub fn prune_degree(full: u32, r: f64, z: u32) -> u32 {
    let fraction = r / becke::bragg_slater(z).max(PRUNE_MIN_RADIUS);
    let reduce = |numerator: u32, denominator: u32| (full * numerator / denominator).max(5);
    if fraction < 0.5 && is_d_block(z) {
        full
    } else if fraction < 0.25 {
        reduce(1, 3)
    } else if fraction < 0.5 {
        reduce(1, 2)
    } else if fraction < 4.0 {
        full
    } else {
        reduce(1, 2)
    }
}

impl GridSettings {
    /// Allocation-free upper bound before pruning and weight screening.
    ///
    /// # Errors
    /// Refuses empty dimensions and point-count overflow.
    pub fn max_points(self, atoms: usize) -> Result<usize> {
        let degree = if self.prune {
            self.angular_degree.max(5)
        } else {
            self.angular_degree
        } as usize;
        atoms
            .checked_mul(self.radial)
            .and_then(|n| n.checked_mul(degree / 2 + 1))
            .and_then(|n| n.checked_mul(degree.checked_add(1)?))
            .filter(|&n| n > 0 && isize::try_from(n).is_ok())
            .ok_or_else(|| qemicore_common::QError::InvalidInput {
                field: "grid.points".into(),
                message: "empty or overflowing grid dimensions".into(),
            })
    }

    /// Angular degree of the shell at radius `r` around an atom of element
    /// `z`: the pruned one when pruning is on, the full one otherwise.
    fn shell_degree(self, r: f64, z: u32) -> u32 {
        if self.prune {
            prune_degree(self.angular_degree, r, z)
        } else {
            self.angular_degree
        }
    }

    /// Points [`MolecularGrid::build`] visits for `mol`: every radial shell of
    /// every atom at the angular rule `GridSettings::shell_degree` gives it.
    ///
    /// An upper bound on the grid's length that follows the pruning, where
    /// [`GridSettings::max_points`] counts every shell at the full rule. The
    /// builder then drops the points whose Becke share is below its cutoff, and
    /// nothing else, so this exceeds the grid by exactly those. It reads the
    /// elements and not their positions: a displaced geometry has the same
    /// count. Without pruning the two bounds are equal.
    ///
    /// # Errors
    /// As [`GridSettings::max_points`].
    pub fn pruned_points(self, mol: &Molecule) -> Result<usize> {
        // Validates the dimensions and bounds the sum below, which therefore
        // cannot overflow.
        let bound = self.max_points(mol.atoms.len())?;
        if !self.prune {
            return Ok(bound);
        }
        let mut per_element: BTreeMap<u32, usize> = BTreeMap::new();
        let mut points = 0_usize;
        for atom in &mol.atoms {
            points += *per_element.entry(atom.z).or_insert_with(|| {
                RadialGrid::mura_knowles(self.radial, atom.z)
                    .radii
                    .iter()
                    .map(|r| sphere::rule_len(self.shell_degree(*r, atom.z)))
                    .sum()
            });
        }
        Ok(points)
    }

    /// Coarse: for scans where the grid is not the limiting error.
    #[must_use]
    pub fn coarse() -> Self {
        Self {
            radial: 35,
            angular_degree: 17,
            prune: true,
        }
    }

    /// The default. Integrates an atom-centred Gaussian on water to `2e-8`, in
    /// about 31500 points.
    #[must_use]
    pub fn medium() -> Self {
        Self {
            radial: 60,
            angular_degree: 29,
            prune: true,
        }
    }

    /// Fine: for confirming that a result at [`GridSettings::medium`] is
    /// grid-converged.
    #[must_use]
    pub fn fine() -> Self {
        Self {
            radial: 90,
            angular_degree: 41,
            prune: true,
        }
    }
}

impl Default for GridSettings {
    fn default() -> Self {
        Self::medium()
    }
}

/// A molecular integration grid: points in space with weights.
///
/// Everything about how it was built is already folded in — the radial
/// Jacobian, the spherical weight, and the Becke partition — so integrating is
/// a dot product against the values at [`MolecularGrid::points`].
#[derive(Debug, Clone)]
pub struct MolecularGrid {
    /// Points, in Bohr.
    pub points: Vec<Point>,
    /// Quadrature weights.
    pub weights: Vec<f64>,
    /// Settings the grid was built from, recorded for provenance.
    pub settings: GridSettings,
    /// The atom each point belongs to and moves with.
    pub owners: Vec<usize>,
    /// Each point's radial × angular weight before the Becke partition, so
    /// the partition's derivative can be applied to it.
    pub unpartitioned: Vec<f64>,
    /// The partition, kept for its derivatives.
    pub partition: Partition,
}

impl MolecularGrid {
    /// Build the grid for a molecule.
    ///
    /// # Errors
    /// Refuses elements outside the reviewed H–La, Hf–Rn atomic-grid data
    /// ([`REVIEWED_ELEMENTS`]) and returns
    /// [`qemicore_common::QError::Cancelled`] if the run is cancelled.
    pub fn build(ctx: &Ctx, mol: &Molecule, settings: GridSettings) -> Result<Self> {
        ctx.check_cancelled()?;
        if let Some(atom) = mol.atoms.iter().find(|a| !has_reviewed_atomic_data(a.z)) {
            return Err(qemicore_common::QError::Unsupported {
                what: format!("native molecular-grid metadata for Z={}", atom.z),
                hint: Some("reviewed atomic-grid data cover H-La and Hf-Rn (Z 1-57, 72-86); symbol recognition does not supply DFT radii".into()),
            });
        }
        // The library-path guard: the CLI's resolver refuses a zero radial
        // count with a named field, but a direct caller used to reach the
        // quadrature's `assert!` and get a panic where an error was owed.
        if settings.radial == 0 {
            return Err(qemicore_common::QError::InvalidInput {
                field: "grid.radial".into(),
                message: "a grid needs at least one radial shell".into(),
            });
        }
        let partition = Partition::new(mol);
        let mut scratch = becke::PartitionScratch::new(mol.atoms.len());
        // Angular rules are shared across atoms and shells: pruning uses only a
        // handful of distinct degrees, and rebuilding one per shell would
        // dominate the cost of building the grid.
        let mut rules: BTreeMap<u32, AngularGrid> = BTreeMap::new();

        let mut points = Vec::new();
        let mut weights = Vec::new();
        let mut owners = Vec::new();
        let mut unpartitioned = Vec::new();

        for (index, atom) in mol.atoms.iter().enumerate() {
            ctx.check_cancelled()?;
            let radial = RadialGrid::mura_knowles(settings.radial, atom.z);

            for (r, radial_weight) in radial.radii.iter().zip(radial.weights.iter()) {
                let degree = settings.shell_degree(*r, atom.z);
                let angular = rules
                    .entry(degree)
                    .or_insert_with(|| AngularGrid::for_degree(degree));

                for (direction, angular_weight) in
                    angular.directions.iter().zip(angular.weights.iter())
                {
                    let p = Point::bohr(
                        atom.position.x + r * direction.x,
                        atom.position.y + r * direction.y,
                        atom.position.z + r * direction.z,
                    );
                    let share = partition.weight_with(index, p, &mut scratch);
                    if share > PARTITION_CUTOFF {
                        points.push(p);
                        weights.push(radial_weight * angular_weight * share);
                        owners.push(index);
                        unpartitioned.push(radial_weight * angular_weight);
                    }
                }
            }
        }
        Ok(Self {
            points,
            weights,
            settings,
            owners,
            unpartitioned,
            partition,
        })
    }

    /// Number of points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the grid has no points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// `Σ wᵢ f(rᵢ)`.
    pub fn integrate(&self, values: &[f64]) -> f64 {
        let mut acc = 0.0;
        for (w, v) in self.weights.iter().zip(values.iter()) {
            acc += w * v;
        }
        acc
    }
}

/// Which rules a molecular grid is built from.
///
/// [`GridScheme::Product`] is the default and the grid of every recorded
/// number: [`MolecularGrid::build`]. [`GridScheme::Lebedev`] is opt-in
/// ([`MolecularGrid::build_scheme`]); nothing in this crate selects it
/// unless a caller asks.
///
/// # What `Lebedev` is
///
/// - Angular: the Lebedev rule with positive weights, exact at least to the
///   setting's degree, nearest in size to the Gauss product rule of that
///   degree ([`lebedev::matched`]): settings 17, 29 and 41 take 170, 434 and
///   974 points where the product rule has 162, 450 and 882.
/// - Radial: the same Mura–Knowles map on uniform nodes
///   ([`radial::RadialGrid::mura_knowles_uniform`]); hydrogen and helium
///   take five sixths of the setting's shells, every other element the
///   setting ([`radial::shells`]).
/// - Partition: Becke's, the same as the product grid's.
/// - Order: each atom's points along a Morton curve, so that consecutive
///   points are neighbours.
///
/// # What it buys, measured
///
/// Self-consistent cc-pVDZ energies against an unpruned (250, 59) Lebedev
/// grid for water, methanol, H₂S, N₂, LiF and NH₂ (`examples/grid_study.rs`,
/// `levels`). Largest absolute error in Eh over the molecules, Lebedev /
/// product, and the point count against the product grid's:
///
/// | level | SVWN | PBE | B3LYP | r²SCAN | points |
/// |---|---|---|---|---|---|
/// | coarse | 7.8e-4 / 3.3e-3 | 8.6e-4 / 3.9e-3 | 6.9e-4 / 3.4e-3 | 1.5e-3 / 3.2e-3 | +9 to +19 % |
/// | medium | 1.6e-6 / 2.7e-5 | 6.7e-6 / 1.6e-4 | 4.4e-6 / 1.9e-4 | 9.7e-5 / 4.7e-4 | +1 to +15 % |
/// | fine | 4.4e-7 / 8.2e-6 | 1.1e-7 / 2.2e-5 | 2.7e-7 / 6.1e-6 | 6.5e-6 / 1.7e-4 | +13 to +27 % |
///
/// More accurate at every level, by a factor of 5 to 30 on the medium and
/// fine levels, on 1 to 27 per cent more points: it is not cheaper. Of the
/// 62 energies behind the table nine are further from the limit than the
/// product grid's, each where the product grid's own error was below 3e-7
/// Eh by cancellation or the functional is below its floor. A molecule
/// without hydrogen has the larger excess of points, because uniform nodes
/// put 22 of 60 shells in the full-rule band where Gauss nodes put 16.
///
/// # What is validated under it
///
/// Self-consistent energies of LDA, GGA and global-hybrid functionals; the
/// r²SCAN family and B97M-D4 at the floors of
/// [`crate::functional::Functional::lebedev_grid`], against the PySCF
/// references of the product-grid tests at their tolerances
/// (`tests/lebedev_scheme.rs`). Not validated, and for a caller to refuse:
/// SCAN and ωB97M-V (no measurement at a floor of this scheme), the
/// range-separated and VV10 routes (they build their own product grids),
/// and every response property — on this scheme the TDDFT kernel of H₂ and
/// HeH⁺ with B3LYP stands 2e-6 to 5e-6 from its finite difference and the
/// X2C nuclear response 1.9e-5 from its, where the product grid passes
/// `tests/tddft_dense.rs` and `tests/x2c_response.rs`; the cause is not
/// identified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GridScheme {
    /// Gauss product spheres on Gauss–Legendre Mura–Knowles shells, one
    /// shell count for every element, points in generation order.
    #[default]
    Product,
    /// Lebedev spheres of the product rule's size on uniform Mura–Knowles
    /// shells, five sixths of them on hydrogen and helium, points in Morton
    /// order.
    Lebedev,
}

fn no_such_rule(degree: u32) -> qemicore_common::QError {
    qemicore_common::QError::InvalidInput {
        field: "grid.angular_degree".into(),
        message: format!(
            "no Lebedev rule integrates degree {degree}; the largest tabulated degree is {}",
            lebedev::MAX_DEGREE
        ),
    }
}

/// Edge of the lattice the Morton order of an atom's points is taken on, in
/// Bohr, and the number of cells each way from the nucleus.
const ORDER_CELL: f64 = 0.0625;
const ORDER_HALF_SPAN: f64 = 512.0;

/// Position of `p` on the Morton (Z-order) curve of the lattice centred on
/// `center`: a function of the displacement from the nucleus alone.
fn order_key(p: Point, center: Point) -> u32 {
    let cell = |d: f64| {
        let index = (d / ORDER_CELL + ORDER_HALF_SPAN)
            .floor()
            .clamp(0.0, 2.0 * ORDER_HALF_SPAN - 1.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to 0..1024 above"
        )]
        let index = index as u32;
        // Spread the ten bits three apart.
        let mut x = index & 0x3ff;
        x = (x | (x << 16)) & 0x0300_00ff;
        x = (x | (x << 8)) & 0x0300_f00f;
        x = (x | (x << 4)) & 0x030c_30c3;
        (x | (x << 2)) & 0x0924_9249
    };
    cell(p.x - center.x) | (cell(p.y - center.y) << 1) | (cell(p.z - center.z) << 2)
}

impl GridSettings {
    /// [`GridSettings::max_points`] for `scheme`: under
    /// [`GridScheme::Lebedev`] every atom counted with the setting's shells
    /// at the full rule.
    ///
    /// # Errors
    /// As [`GridSettings::max_points`]; under [`GridScheme::Lebedev`] also a
    /// degree beyond [`lebedev::MAX_DEGREE`].
    pub fn max_points_under(self, scheme: GridScheme, atoms: usize) -> Result<usize> {
        if scheme == GridScheme::Product {
            return self.max_points(atoms);
        }
        // Validates the dimensions.
        self.max_points(atoms)?;
        let degree = if self.prune {
            self.angular_degree.max(5)
        } else {
            self.angular_degree
        };
        let rule = lebedev::rule_len(degree).ok_or_else(|| no_such_rule(self.angular_degree))?;
        atoms
            .checked_mul(self.radial)
            .and_then(|n| n.checked_mul(rule))
            .filter(|&n| n > 0 && isize::try_from(n).is_ok())
            .ok_or_else(|| qemicore_common::QError::InvalidInput {
                field: "grid.points".into(),
                message: "empty or overflowing grid dimensions".into(),
            })
    }

    /// [`GridSettings::pruned_points`] for `scheme`: the points
    /// [`MolecularGrid::build_scheme`] visits for `mol`, which exceed the
    /// grid by those the partition cutoff drops.
    ///
    /// # Errors
    /// As [`GridSettings::max_points_under`].
    pub fn pruned_points_under(self, scheme: GridScheme, mol: &Molecule) -> Result<usize> {
        if scheme == GridScheme::Product {
            return self.pruned_points(mol);
        }
        // Bounds the sum below, which therefore cannot overflow.
        self.max_points_under(scheme, mol.atoms.len())?;
        let mut per_element: BTreeMap<u32, usize> = BTreeMap::new();
        let mut points = 0_usize;
        for atom in &mol.atoms {
            let count = if let Some(count) = per_element.get(&atom.z) {
                *count
            } else {
                let mut count = 0_usize;
                let shells = radial::shells(self.radial, atom.z);
                for r in &RadialGrid::mura_knowles_uniform(shells, atom.z).radii {
                    let degree = self.shell_degree(*r, atom.z);
                    count += lebedev::rule_len(degree).ok_or_else(|| no_such_rule(degree))?;
                }
                per_element.insert(atom.z, count);
                count
            };
            points += count;
        }
        Ok(points)
    }
}

impl MolecularGrid {
    /// Build the grid of `scheme` for a molecule. [`GridScheme::Product`] is
    /// [`MolecularGrid::build`], bit for bit.
    ///
    /// Under [`GridScheme::Lebedev`] the rules are fixed to the laboratory
    /// axes, as the product rule's are; atoms come in order and, within an
    /// atom, points by Morton key and then by generation order (shells
    /// outward, the rule's own order within one). The grid is a function of
    /// the coordinates as given and of nothing else.
    ///
    /// # Errors
    /// As [`MolecularGrid::build`]; under [`GridScheme::Lebedev`] also an
    /// angular degree beyond [`lebedev::MAX_DEGREE`].
    pub fn build_scheme(
        ctx: &Ctx,
        mol: &Molecule,
        settings: GridSettings,
        scheme: GridScheme,
    ) -> Result<Self> {
        if scheme == GridScheme::Product {
            return Self::build(ctx, mol, settings);
        }
        // The refusals of the product builder, by the product builder: an
        // unreviewed element, an empty grid, cancellation.
        settings.max_points_under(scheme, mol.atoms.len().max(1))?;
        Self::build(
            ctx,
            mol,
            GridSettings {
                radial: settings.radial.min(1),
                angular_degree: 3,
                prune: false,
            },
        )?;
        let partition = Partition::new(mol);
        let mut scratch = becke::PartitionScratch::new(mol.atoms.len());
        let mut rules: BTreeMap<u32, AngularGrid> = BTreeMap::new();

        let mut points = Vec::new();
        let mut weights = Vec::new();
        let mut owners = Vec::new();
        let mut unpartitioned = Vec::new();
        // One atom's points in generation order, before they are ordered.
        let mut atom_points: Vec<(u32, Point, f64, f64)> = Vec::new();

        for (index, atom) in mol.atoms.iter().enumerate() {
            ctx.check_cancelled()?;
            let radial =
                RadialGrid::mura_knowles_uniform(radial::shells(settings.radial, atom.z), atom.z);
            atom_points.clear();

            for (r, radial_weight) in radial.radii.iter().zip(radial.weights.iter()) {
                let degree = settings.shell_degree(*r, atom.z);
                let angular = match rules.entry(degree) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => entry
                        .insert(AngularGrid::lebedev(degree).ok_or_else(|| no_such_rule(degree))?),
                };
                for (direction, angular_weight) in
                    angular.directions.iter().zip(angular.weights.iter())
                {
                    let p = Point::bohr(
                        atom.position.x + r * direction.x,
                        atom.position.y + r * direction.y,
                        atom.position.z + r * direction.z,
                    );
                    let share = partition.weight_with(index, p, &mut scratch);
                    if share > PARTITION_CUTOFF {
                        atom_points.push((
                            order_key(p, atom.position),
                            p,
                            radial_weight * angular_weight * share,
                            radial_weight * angular_weight,
                        ));
                    }
                }
            }
            // Stable: equal keys keep their generation order.
            atom_points.sort_by_key(|entry| entry.0);
            for &(_, p, weight, raw) in &atom_points {
                points.push(p);
                weights.push(weight);
                owners.push(index);
                unpartitioned.push(raw);
            }
        }
        Ok(Self {
            points,
            weights,
            settings,
            owners,
            unpartitioned,
            partition,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::Atom;

    #[test]
    fn unreviewed_elements_cannot_acquire_fallback_atomic_grid_metadata() {
        let ctx = Ctx::new();
        // The fourth row has reviewed data since 2026-10-20, Rb-La and Hf-Rn
        // since 2026-10-26; each builds.
        for z in [19, 26, 36, 37, 54, 57, 72, 79, 86] {
            let mol = Molecule::new(
                vec![Atom {
                    z,
                    position: Point::bohr(0., 0., 0.),
                }],
                0,
                if z.is_multiple_of(2) { 1 } else { 2 },
            )
            .unwrap();
            let grid = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap();
            assert!(!grid.points.is_empty(), "Z = {z}");
        }
        // No lanthanide (Ce-Lu) and nothing past radon.
        for z in [0, 58, 64, 71, 87, 118] {
            let mol = Molecule::new(
                vec![Atom {
                    z,
                    position: Point::bohr(0., 0., 0.),
                }],
                0,
                if z.is_multiple_of(2) { 1 } else { 2 },
            )
            .unwrap();
            let error = MolecularGrid::build(&ctx, &mol, GridSettings::coarse()).unwrap_err();
            assert_eq!(error.code(), "UNSUPPORTED");
            assert_eq!(ctx.memory().used(), 0);
        }
        ctx.cancel_token().cancel();
        let mol = Molecule::new(
            vec![Atom::new("Fe", Point::bohr(0., 0., 0.)).unwrap()],
            0,
            5,
        )
        .unwrap();
        assert_eq!(
            MolecularGrid::build(&ctx, &mol, GridSettings::coarse())
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }

    fn neon() -> Molecule {
        Molecule::new(
            vec![Atom::new("Ne", Point::bohr(0.0, 0.0, 0.0)).expect("Ne")],
            0,
            1,
        )
        .expect("molecule")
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

    /// A normalized Gaussian integrates to one, wherever it is centred.
    ///
    /// This tests the radial rule, the spherical rule and the Becke partition
    /// together, on a function with a closed form — including the case where the
    /// function sits on one atom and the grid belongs to three.
    #[test]
    fn a_normalized_gaussian_integrates_to_one() {
        let ctx = Ctx::new();
        let mol = water();

        for (settings, tolerance) in [(GridSettings::medium(), 1e-7), (GridSettings::fine(), 1e-8)]
        {
            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            for (label, center, exponent) in [
                ("on oxygen", mol.atoms[0].position, 1.5_f64),
                ("on hydrogen", mol.atoms[1].position, 0.8),
                ("tight on oxygen", mol.atoms[0].position, 40.0),
            ] {
                let norm = (exponent / std::f64::consts::PI).powf(1.5);
                let values: Vec<f64> = grid
                    .points
                    .iter()
                    .map(|p| {
                        let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
                        norm * (-exponent * (dx * dx + dy * dy + dz * dz)).exp()
                    })
                    .collect();
                let got = grid.integrate(&values);
                assert!(
                    (got - 1.0).abs() < tolerance,
                    "{label} at {settings:?}: integrates to {got:.12}, not 1"
                );
            }
        }
    }

    /// Pruning must buy points without costing accuracy. Both halves are
    /// asserted, because either alone would let the other slide.
    #[test]
    fn pruning_keeps_the_accuracy_and_drops_most_of_the_points() {
        let ctx = Ctx::new();
        let mol = water();
        let center = mol.atoms[0].position;

        let run = |prune: bool| {
            let settings = GridSettings {
                radial: 60,
                angular_degree: 29,
                prune,
            };
            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            let norm = (1.5_f64 / std::f64::consts::PI).powf(1.5);
            let values: Vec<f64> = grid
                .points
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
                    norm * (-1.5 * (dx * dx + dy * dy + dz * dz)).exp()
                })
                .collect();
            ((grid.integrate(&values) - 1.0).abs(), grid.len())
        };

        let (full_error, full_points) = run(false);
        let (pruned_error, pruned_points) = run(true);

        let fraction = pruned_points as f64 / full_points as f64;
        assert!(
            fraction < 0.75,
            "pruning kept {:.0}% of the points, which is not worth the complexity",
            fraction * 100.0
        );
        assert!(
            pruned_error < 2.0 * full_error,
            "pruning cost real accuracy: {pruned_error:e} against {full_error:e}"
        );
    }

    /// The bound a planner reads counts the shells the builder visits, at the
    /// rule pruning gives each, and the grid falls short of it only by what
    /// the partition cutoff drops.
    ///
    /// The shell counts were taken apart from this crate, from the
    /// Mura-Knowles radii `-5 ln(1 - x^3)` at the Gauss-Legendre nodes of
    /// `(0, 1)` and the regions of [`prune_degree`] for a pruning radius at
    /// its 1.5 Bohr floor, which is hydrogen's and oxygen's: below 0.375 Bohr
    /// a third of the degree, below 0.75 half, below 6 all of it, beyond 6
    /// half again. The grid lengths are the ones the tables above quote.
    #[test]
    fn the_pruned_bound_counts_the_shells_the_builder_visits() {
        let ctx = Ctx::new();
        let mol = water();
        for (settings, shells, rules, built) in [
            (
                GridSettings::coarse(),
                [16_usize, 2, 10, 7],
                [18_usize, 45, 162, 45],
                6_867_usize,
            ),
            (
                GridSettings::medium(),
                [27, 4, 16, 13],
                [50, 120, 450, 120],
                31_464,
            ),
            (
                GridSettings::fine(),
                [40, 6, 25, 19],
                [98, 231, 882, 231],
                94_311,
            ),
        ] {
            assert_eq!(shells.iter().sum::<usize>(), settings.radial);
            let per_atom: usize = shells.iter().zip(rules).map(|(n, rule)| n * rule).sum();
            let bound = settings.pruned_points(&mol).expect("bound");
            assert_eq!(bound, 3 * per_atom, "{settings:?}");
            assert!(bound < settings.max_points(3).expect("bound") / 2);

            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            assert_eq!(grid.len(), built, "{settings:?}");
            // Under two points in a hundred are dropped by the cutoff (72 of
            // 6939, 306 of 31770 and 924 of 95235): the points deep in another
            // atom's cell, never a nucleus's own.
            assert!(built <= bound && 50 * (bound - built) < bound);

            // Without pruning every shell carries the full rule.
            let full = GridSettings {
                prune: false,
                ..settings
            };
            assert_eq!(
                full.pruned_points(&mol).expect("bound"),
                full.max_points(3).expect("bound")
            );
        }
    }

    /// Refining the grid never drops more of the integrand: a lone atom
    /// owns all of space, so it keeps every point it visits, the innermost
    /// shells included, and a function as tight as a bromine 1s primitive
    /// integrates to one on a large grid.
    ///
    /// Until 2026-10-26 the builder cut on the product weight at `1e-14`.
    /// That dropped the shells inside 1.4e-4 Bohr on the (150, 29) grid
    /// (7 050 of 67 500 points) and inside 3.9e-4 Bohr on (300, 59) (64 800
    /// of 540 000), and with them 6.8e-7 and 6.9e-6 of this Gaussian's norm,
    /// against 2e-14 and 9e-15 now: the finer grid was the worse one. On
    /// all-electron HBr it raised the SVWN energy 2.4e-5 Eh above PySCF's
    /// converged value on (300, 59).
    #[test]
    fn a_lone_atom_keeps_every_point_and_a_core_function_integrates_to_one() {
        let ctx = Ctx::new();
        let mol = Molecule::new(
            vec![Atom::new("Br", Point::bohr(0.0, 0.0, 0.0)).expect("Br")],
            0,
            2,
        )
        .expect("molecule");
        let exponent = 1.0e4_f64;
        let norm = (exponent / std::f64::consts::PI).powf(1.5);
        for (radial, angular_degree, tolerance) in [(150, 29, 1e-12), (300, 59, 1e-12)] {
            let settings = GridSettings {
                radial,
                angular_degree,
                prune: false,
            };
            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            assert_eq!(grid.len(), settings.max_points(1).expect("bound"));
            let values: Vec<f64> = grid
                .points
                .iter()
                .map(|p| norm * (-exponent * (p.x * p.x + p.y * p.y + p.z * p.z)).exp())
                .collect();
            let error = (grid.integrate(&values) - 1.0).abs();
            assert!(error < tolerance, "{settings:?}: {error:e}");
        }
    }

    /// The regions scale with the atom: sodium's radius is above the floor
    /// and its radial rule is the diffuse one, so its shells fall differently
    /// from hydrogen's (29, 5, 18 and 8 of sixty against 27, 4, 16 and 13).
    #[test]
    fn the_pruned_bound_follows_each_element() {
        let mol = Molecule::new(
            vec![
                Atom::new("Na", Point::bohr(0.0, 0.0, 0.0)).expect("Na"),
                Atom::new("H", Point::bohr(0.0, 0.0, 3.6)).expect("H"),
            ],
            0,
            1,
        )
        .expect("molecule");
        let settings = GridSettings::medium();
        let sodium = 29 * 50 + 5 * 120 + 18 * 450 + 8 * 120;
        let hydrogen = 27 * 50 + 4 * 120 + 16 * 450 + 13 * 120;
        assert_eq!(
            settings.pruned_points(&mol).expect("bound"),
            sodium + hydrogen
        );
        let grid = MolecularGrid::build(&Ctx::new(), &mol, settings).expect("grid");
        assert!(grid.len() <= sodium + hydrogen);
    }

    /// Pruning never lowers a rule below degree five, so on a grid coarser
    /// than that it raises the rule outside the valence region, and the count
    /// follows the builder there too: 21 shells of 3 x 6 directions and nine
    /// of 3 x 5 for hydrogen at thirty shells and degree four.
    #[test]
    fn the_pruned_bound_holds_below_the_pruning_floor_and_refuses_an_empty_grid() {
        let mol = Molecule::new(
            vec![Atom::new("H", Point::bohr(0.0, 0.0, 0.0)).expect("H")],
            0,
            2,
        )
        .expect("molecule");
        let settings = GridSettings {
            radial: 30,
            angular_degree: 4,
            prune: true,
        };
        assert_eq!(
            settings.pruned_points(&mol).expect("bound"),
            21 * 18 + 9 * 15
        );
        assert_eq!(settings.max_points(1).expect("bound"), 30 * 18);
        let grid = MolecularGrid::build(&Ctx::new(), &mol, settings).expect("grid");
        assert!(grid.len() <= 21 * 18 + 9 * 15);

        let empty = GridSettings {
            radial: 0,
            ..settings
        };
        assert_eq!(
            empty.pruned_points(&mol).expect_err("refused").code(),
            "INVALID_INPUT"
        );
    }

    /// The two hard cases, and what they actually cost.
    ///
    /// Measured on water, relative error of a normalized Gaussian:
    ///
    /// | | points | tight, on O | valence, on O | valence, on H | diffuse, on H | off-centre |
    /// |---|---|---|---|---|---|---|
    /// | coarse | 6867 | 5.4e-6 | 1.2e-6 | 2.1e-5 | 1.0e-4 | 3.3e-4 |
    /// | medium | 31464 | 1.9e-8 | 2.0e-8 | 2.4e-9 | 2.5e-6 | 6.6e-6 |
    /// | fine | 94311 | 4.8e-10 | 6.0e-10 | 3.1e-9 | 4.8e-8 | 1.7e-7 |
    ///
    /// Tight and valence functions — what a minimal or double-zeta basis is made
    /// of — are handled to `1e-8` at the default. Diffuse functions on small
    /// atoms and functions centred away from every nucleus are two to three
    /// orders worse, and both converge on refinement rather than plateauing.
    ///
    /// This matters for what the grid can be trusted with: an augmented basis
    /// set has genuinely diffuse functions, and `medium` is not converged for
    /// them at `1e-8`.
    ///
    /// None of this is a defect: an atom-centred grid is built for atom-centred
    /// functions. It is recorded because the figures are measured rather than
    /// assumed to be small, and because the same weakness reaches anything
    /// genuinely delocalized.
    #[test]
    fn an_off_centre_function_is_the_grids_weak_case() {
        let ctx = Ctx::new();
        let mol = water();
        let center = Point::bohr(0.4, -0.3, 1.1);
        let error_at = |settings| {
            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            let norm = (0.6_f64 / std::f64::consts::PI).powf(1.5);
            let values: Vec<f64> = grid
                .points
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
                    norm * (-0.6 * (dx * dx + dy * dy + dz * dz)).exp()
                })
                .collect();
            (grid.integrate(&values) - 1.0).abs()
        };

        let medium = error_at(GridSettings::medium());
        let fine = error_at(GridSettings::fine());
        assert!(
            medium > 1e-7,
            "the off-centre case is no longer the weak one ({medium:e}); the \
             table above needs revisiting"
        );
        assert!(medium < 1e-4, "medium gives {medium:e}");
        assert!(
            fine < 0.2 * medium,
            "refining did not help: {fine:e} against {medium:e}"
        );
    }

    /// A diffuse function on a small atom is the other weak case, and it must
    /// keep converging rather than sit on a floor.
    #[test]
    fn a_diffuse_function_on_hydrogen_converges_on_refinement() {
        let ctx = Ctx::new();
        let mol = water();
        let center = mol.atoms[1].position;
        let error_at = |settings| {
            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            let norm = (0.25_f64 / std::f64::consts::PI).powf(1.5);
            let values: Vec<f64> = grid
                .points
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
                    norm * (-0.25 * (dx * dx + dy * dy + dz * dz)).exp()
                })
                .collect();
            (grid.integrate(&values) - 1.0).abs()
        };
        let coarse = error_at(GridSettings::coarse());
        let medium = error_at(GridSettings::medium());
        let fine = error_at(GridSettings::fine());
        assert!(medium < 0.1 * coarse, "{medium:e} against {coarse:e}");
        assert!(fine < 0.1 * medium, "{fine:e} against {medium:e}");
    }

    /// The partition must not leak: a function centred on one atom of a molecule
    /// integrates to the same value as it does on its own.
    #[test]
    fn the_partition_conserves_a_single_centre_integral() {
        let ctx = Ctx::new();
        let alone = MolecularGrid::build(&ctx, &neon(), GridSettings::medium()).expect("grid");
        let together = MolecularGrid::build(&ctx, &water(), GridSettings::medium()).expect("grid");

        let center = Point::bohr(0.0, 0.0, 0.0);
        let integrate = |g: &MolecularGrid| {
            let values: Vec<f64> = g
                .points
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
                    (-1.2 * (dx * dx + dy * dy + dz * dz)).exp()
                })
                .collect();
            g.integrate(&values)
        };
        let difference = (integrate(&alone) - integrate(&together)).abs();
        assert!(
            difference < 1e-6,
            "the same Gaussian gives different answers on the two grids, by {difference:e}"
        );
    }

    /// Finer settings must integrate better, or "fine" is a label with nothing
    /// behind it.
    #[test]
    fn finer_settings_integrate_more_accurately() {
        let ctx = Ctx::new();
        let mol = water();
        let center = mol.atoms[0].position;

        let mut previous = f64::INFINITY;
        for settings in [
            GridSettings::coarse(),
            GridSettings::medium(),
            GridSettings::fine(),
        ] {
            let grid = MolecularGrid::build(&ctx, &mol, settings).expect("grid");
            let norm = (0.9_f64 / std::f64::consts::PI).powf(1.5);
            let values: Vec<f64> = grid
                .points
                .iter()
                .map(|p| {
                    let (dx, dy, dz) = (p.x - center.x, p.y - center.y, p.z - center.z);
                    norm * (-0.9 * (dx * dx + dy * dy + dz * dz)).exp()
                })
                .collect();
            let error = (grid.integrate(&values) - 1.0).abs();
            assert!(
                error <= previous,
                "{settings:?}: error {error:e} is worse than the coarser grid's {previous:e}"
            );
            previous = error;
        }
    }

    #[test]
    fn weights_are_finite_and_points_are_placed() {
        let grid =
            MolecularGrid::build(&Ctx::new(), &water(), GridSettings::coarse()).expect("grid");
        assert!(!grid.is_empty());
        assert_eq!(grid.points.len(), grid.weights.len());
        assert!(grid.weights.iter().all(|w| w.is_finite()));
    }
}
