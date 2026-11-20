//! A quadrature over one unit cell for all-electron Gaussian densities.
//!
//! # The construction
//!
//! A cell-periodic function is integrated over the cell by the atom-centred
//! grids of the atoms of one cell, each the molecular radial rule times the
//! molecular angular rule ([`qemicore_dft::grid`]), each point carrying the
//! weight its atom has there in a partition of unity over **every atom of the
//! crystal**:
//!
//! ```text
//! ∫_cell f = Σ_A∈cell ∫ w_A(r) f(r) dr,     w_A = P_A / Σ_B P_B,   B over all atoms and images
//! ```
//!
//! The identity is exact for any partition that is periodic (`w_{A+T}(r + T)
//! = w_A(r)`) and sums to one at every point: the integral over all space of
//! `w_A f`, summed over the atoms of one cell, covers each point of the cell
//! once through all the images. What remains is the quadrature error of the
//! radial and angular rules on each `w_A f`.
//!
//! # The partition: Becke's switch on a compact interval
//!
//! The molecular grid uses Becke's cell function in the variable
//! `μ_BC = (r_B − r_C)/R_BC` on the whole of `[−1, 1]`, where it approaches
//! zero and one only algebraically: an atom two hundred times further from a
//! point than its nearest atom still holds `1e-15` of it. In a molecule that
//! tail is summed over a handful of atoms; in a crystal it is a lattice sum
//! that no finite neighbour list reproduces, so the weights of the images
//! would sum to one only up to a truncation. Stratmann, Scuseria and Frisch
//! removed the tail by letting the cell function be *exactly* one and zero
//! outside `|μ| < a`, with `a = 0.64`. That idea is used here, with Becke's
//! own thrice-iterated polynomial inside the interval:
//!
//! ```text
//! s(μ) = ½ [1 − f(f(f(μ/a)))],   f(t) = (3t − t³)/2   for |μ| < a,   1 and 0 beyond
//! P_B(r) = Π_C s(μ_BC(r))  over the atoms C within R_n of B,     R_n = 2ρ/(1 − a)
//! ```
//!
//! where `ρ` is half the longest body diagonal of the cell, which is at least
//! the distance from any point to its nearest atom. `1 − f∘f∘f` vanishes at
//! the edge like the eighth power of the distance to it, so `s` joins its end
//! values with seven continuous derivatives. That matters: with the
//! seventh-degree polynomial of the original scheme, which has three, the
//! exchange–correlation energy of H2 in a 14 Bohr box was off by `2.3e-6`
//! Hartree on the sixty-shell grid and needed 150 radial shells to reach
//! `1e-7`; with this one the same grid is within `1.1e-7`. No atomic size
//! adjustment is applied, as in the scheme of Stratmann and co-workers.
//!
//! # Why every sum here is finite, exactly
//!
//! Write `κ = (1 + a)/(1 − a)` (4.556) and `r_min(r)` for the distance from
//! `r` to its nearest atom `N`.
//!
//! 1. *A factor is exactly one unless `R_BC (1 − a) < 2 r_B`.* `μ_BC > −a`
//!    needs `r_C < r_B + a R_BC`, and `r_C ≥ R_BC − r_B`.
//! 2. *`P_B` vanishes beyond `κρ` from `B`.* On the ray from `B` through `r`,
//!    at distance `κρ`, some atom `C` is within `ρ`; it is within `R_n` of
//!    `B`, and there `μ_BC ≥ (κ − 1)/(κ + 1) = a`. `r_B − r_C` does not
//!    decrease outward along the ray, so the factor stays zero.
//! 3. *`P_B(r) = 0` whenever `r_B ≥ κ r_min(r)`.* If `r_B ≤ κρ` then `N` is
//!    within `(κ + 1)ρ = R_n` of `B`, and `μ_BN ≥ (r_B − r_min)/(r_B + r_min)
//!    ≥ a`; otherwise by 2.
//!
//! So the denominator at a point is a sum over the atoms within `κ r_min` of
//! it, each a product over a sorted neighbour list cut by 1, and nothing is
//! left out: the weights of all images sum to one to rounding, an atomic grid
//! needs no cutoff radius because its weight is exactly zero beyond `κρ`, and
//! [`Partition::weight`] can be checked against the brute-force sum over
//! every atom inside that radius, which the tests do. Limiting the product to
//! `R_n` is part of the definition of the partition, not a truncation of it:
//! it differs from the product over all atoms only where `r_B > ρ`.
//!
//! # What is not controlled
//!
//! The quadrature error itself. It is not bounded here; [`crate::rks`]
//! measures it on request as the change of the exchange–correlation energy
//! between two grids. Points are kept whenever their weight is not zero, so
//! nothing is dropped on a threshold.
//!
//! # A crystal needs a finer angular rule than a molecule
//!
//! On an atomic grid the integrand is the density times the partition
//! weight, and in a close-packed crystal that weight is a fuzzy polyhedron
//! with a face for every neighbour, at radii where the density of a solid
//! is not small. Resolving it is the angular rule's job. Measured, the PBE
//! energy per cell of a fixed density (pruned grids, radial shells / degree):
//!
//! | | 35/17 | 60/29 | 60/41 | 90/59 | 150/83 |
//! |---|---|---|---|---|---|
//! | rock-salt LiH, compact basis, error in `E_xc` | 1.8e-3 | 6.0e-5 | 1.7e-5 | 2.9e-6 | reference |
//! | the same, `∫ρ − N` | 7.6e-3 | 3.4e-4 | 4.8e-5 | 1.4e-5 | 2.4e-6 |
//! | H2 in a 14 Bohr cell, error in `E_xc` | 7.6e-5 | 1.1e-7 | 3e-9 | | |
//!
//! The molecular default of sixty shells at degree 29 is a microhartree
//! grid for a molecule in a box and a sixty-microhartree grid for LiH.
//! Doubling the radial shells or switching the pruning off does not change
//! the LiH numbers at degree 29. The grid is centred on the atoms and its
//! angular rule is fixed in space: a rigid translation of the crystal moves
//! the points with it and changes nothing, a rotation changes the energy by
//! the quadrature error.

use std::collections::BTreeMap;

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_dft::grid::prune_degree;
use qemicore_dft::grid::radial::RadialGrid;
use qemicore_dft::grid::sphere::{AngularGrid, rule_len};
use qemicore_tensor::workspace::Reservation;

use crate::cell::Cell;

pub use qemicore_dft::grid::GridSettings;

/// Half-width `a` of the transition region of the cell function in `μ`.
pub const TRANSITION: f64 = 0.64;

/// Most grid points per cell, before the partition removes any.
pub const MAX_GRID_POINTS: usize = 8_000_000;

/// Elements the periodic quadrature admits: H–Kr.
///
/// The molecular grid of `qemicore_dft` reaches radon since 2026-10-26, for
/// valence Kohn–Sham with the def2 ECP; a Gaussian cell carries no ECP and
/// every all-electron basis stops at krypton, so the cell quadrature keeps
/// the range its radial scales and radii were reviewed and tested on here.
pub const REVIEWED_ELEMENTS: std::ops::RangeInclusive<u32> = 1..=36;

/// `κ = (1 + a)/(1 − a)`.
const KAPPA: f64 = (1.0 + TRANSITION) / (1.0 - TRANSITION);

/// Relative slack of every enumeration radius. The cell function is
/// continuous and vanishes at the edge of its support, so an atom on the
/// edge contributes rounding whether or not the slack admits it.
const SLACK: f64 = 1.0 + 1e-12;

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `s(μ)` inside the transition region.
fn switch(mu: f64) -> f64 {
    let mut f = mu / TRANSITION;
    for _ in 0..3 {
        f = 0.5 * f * (3.0 - f * f);
    }
    0.5 * (1.0 - f)
}

/// One atom of the neighbour list of a cell atom.
#[derive(Debug, Clone, Copy)]
struct Neighbour {
    /// Position relative to the atom the list belongs to, in Bohr.
    offset: [f64; 3],
    /// Length of `offset`.
    distance: f64,
}

/// `P_B` at the displacement `u` from `B`, over the sorted neighbours of `B`.
fn cell_function(neighbours: &[Neighbour], u: [f64; 3]) -> f64 {
    let own = norm(u);
    let mut product = 1.0;
    for neighbour in neighbours {
        // Statement 1 of the module documentation: this factor and those of
        // every further neighbour are exactly one.
        if neighbour.distance * (1.0 - TRANSITION) >= 2.0 * own {
            break;
        }
        let other = norm(sub(u, neighbour.offset));
        let mu = (own - other) / neighbour.distance;
        if mu <= -TRANSITION {
            continue;
        }
        if mu >= TRANSITION {
            return 0.0;
        }
        product *= switch(mu);
    }
    product
}

/// The periodic partition of unity of a cell.
#[derive(Debug)]
pub struct Partition<'c, 'a> {
    cell: &'c Cell<'a>,
    positions: Vec<[f64; 3]>,
    neighbours: Vec<Vec<Neighbour>>,
    support: f64,
    range: f64,
}

impl<'c, 'a> Partition<'c, 'a> {
    /// Build the neighbour lists of the atoms of `cell`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for two atoms at one position and
    /// propagates memory, cancellation and lattice-enumeration failures.
    pub fn new(ctx: &Ctx, cell: &'c Cell<'a>) -> Result<Self> {
        let positions: Vec<[f64; 3]> = cell
            .atoms()
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect();
        let half = cell.half_diagonal();
        let range = 2.0 * half / (1.0 - TRANSITION);
        // Atoms within `range` of one atom, from the density of the cell.
        let per_atom = 4.2 * range.powi(3) / cell.volume() * positions.len() as f64;
        let bytes = per_atom * positions.len() as f64 * size_of::<Neighbour>() as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Positive and finite.
        let _memory = Reservation::new(ctx, bytes.min(1e18) as u64)?;
        let mut neighbours = Vec::with_capacity(positions.len());
        for (i, &own) in positions.iter().enumerate() {
            ctx.check_cancelled()?;
            let mut list = Vec::new();
            for (j, &other) in positions.iter().enumerate() {
                for t in cell.translations(sub(own, other), range * SLACK)? {
                    let offset = [0, 1, 2].map(|c| other[c] + t[c] - own[c]);
                    let distance = norm(offset);
                    if distance < 1e-9 {
                        if i == j {
                            continue;
                        }
                        return Err(QError::InvalidInput {
                            field: "gbloch.grid.atoms".into(),
                            message: "two atoms of the crystal share one position".into(),
                        });
                    }
                    list.push(Neighbour { offset, distance });
                }
            }
            list.sort_by(|x, y| x.distance.total_cmp(&y.distance));
            neighbours.push(list);
        }
        Ok(Self {
            cell,
            positions,
            neighbours,
            support: KAPPA * half,
            range,
        })
    }

    /// Radius beyond which the weight of an atom is exactly zero, in Bohr.
    #[must_use]
    pub fn support(&self) -> f64 {
        self.support
    }

    /// Radius `R_n` of the neighbour lists the cell functions run over, in Bohr.
    #[must_use]
    pub fn range(&self) -> f64 {
        self.range
    }

    /// Largest neighbour list of any atom of the cell.
    #[must_use]
    pub fn neighbours(&self) -> usize {
        self.neighbours.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// `P_B(point)` for the image of cell atom `atom` displaced by `shift`.
    #[must_use]
    pub fn cell_function(&self, atom: usize, shift: [f64; 3], point: [f64; 3]) -> f64 {
        let centre = [0, 1, 2].map(|c| self.positions[atom][c] + shift[c]);
        cell_function(&self.neighbours[atom], sub(point, centre))
    }

    /// Every atom of the crystal within `radius` of `point`, as
    /// `(cell atom, displacement from the atom to the point)`.
    fn within(&self, point: [f64; 3], radius: f64) -> Result<Vec<(usize, [f64; 3])>> {
        let mut out = Vec::new();
        for (index, &position) in self.positions.iter().enumerate() {
            let centre = sub(point, position);
            for t in self.cell.translations(centre, radius)? {
                out.push((index, sub(centre, t)));
            }
        }
        Ok(out)
    }

    /// The weight of cell atom `atom`, in the reference cell, at `point`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for an atom index out of range or a
    /// point that is not finite, [`QError::Internal`] if no atom holds the
    /// point, and propagates lattice-enumeration failures.
    pub fn weight(&self, atom: usize, point: [f64; 3]) -> Result<f64> {
        if atom >= self.positions.len() || point.iter().any(|x| !x.is_finite()) {
            return Err(QError::InvalidInput {
                field: "gbloch.grid.weight".into(),
                message: "needs an atom of the cell and a finite point".into(),
            });
        }
        let u = sub(point, self.positions[atom]);
        let own = cell_function(&self.neighbours[atom], u);
        if own == 0.0 {
            return Ok(0.0);
        }
        self.normalise(own, norm(u), point)
    }

    /// `own / Σ_B P_B(point)`, where the atom `own` belongs to is at `distance`.
    fn normalise(&self, own: f64, distance: f64, point: [f64; 3]) -> Result<f64> {
        // The nearest atom is no further than the owner.
        let nearest = self
            .within(point, distance * SLACK + 1e-12)?
            .iter()
            .fold(distance, |m, (_, u)| m.min(norm(*u)));
        // Statement 3: no atom beyond `κ r_min` holds any of the point.
        let mut total = 0.0;
        for (index, u) in self.within(point, KAPPA * nearest * SLACK + 1e-12)? {
            total += cell_function(&self.neighbours[index], u);
        }
        if total > 0.0 && total.is_finite() {
            Ok(own / total)
        } else {
            Err(QError::Internal {
                location: "gbloch::grid::normalise".into(),
                message: "no atom of the crystal holds a grid point".into(),
            })
        }
    }
}

/// A quadrature over one unit cell: points with weights.
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    /// Points in Bohr. They surround their atoms and are not folded into the
    /// cell: a periodic integrand does not care.
    pub points: Vec<[f64; 3]>,
    /// Weights: radial, angular and partition together, in Bohr³.
    pub weights: Vec<f64>,
    /// The atom of the cell each point belongs to.
    pub owners: Vec<usize>,
    /// Atoms in the cell.
    pub atoms: usize,
    /// The radial and angular rules the grid was built from.
    pub settings: GridSettings,
    /// Radial × angular points visited, before the partition removed those of
    /// exactly zero weight.
    pub visited: usize,
    /// Largest distance of a kept point from its atom, in Bohr.
    pub reach: f64,
    /// Radius beyond which the partition weight is exactly zero, in Bohr.
    pub support: f64,
    /// Largest neighbour list of the partition.
    pub neighbours: usize,
}

impl Grid {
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

    /// `Σ w f` over the points, in point order.
    ///
    /// # Panics
    /// If `values` has another length than the grid.
    #[must_use]
    pub fn integrate(&self, values: &[f64]) -> f64 {
        assert_eq!(values.len(), self.weights.len());
        let mut acc = 0.0;
        for (w, v) in self.weights.iter().zip(values) {
            acc += w * v;
        }
        acc
    }

    /// The grid of the `n[0] × n[1] × n[2]` supercell that is this grid
    /// repeated in every cell of it: the same points and weights displaced by
    /// the lattice vectors `vectors` of this grid's own cell, cells ordered
    /// with the last index fastest and atoms inside each cell.
    ///
    /// A quadrature of the supercell that is exactly `n[0] n[1] n[2]` copies
    /// of the primitive one, which is what makes the supercell and the k-mesh
    /// it folds to integrate the same numbers.
    #[must_use]
    pub fn replicated(&self, vectors: [[f64; 3]; 3], n: [u32; 3]) -> Self {
        let copies = (n[0] * n[1] * n[2]) as usize;
        let mut out = Self {
            points: Vec::with_capacity(self.len() * copies),
            weights: Vec::with_capacity(self.len() * copies),
            owners: Vec::with_capacity(self.len() * copies),
            atoms: self.atoms * copies,
            visited: self.visited * copies,
            ..self.clone()
        };
        let mut copy = 0;
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let f = [f64::from(i), f64::from(j), f64::from(k)];
                    let shift = [0, 1, 2].map(|c| {
                        f[0] * vectors[0][c] + f[1] * vectors[1][c] + f[2] * vectors[2][c]
                    });
                    for ((point, &weight), &owner) in
                        self.points.iter().zip(&self.weights).zip(&self.owners)
                    {
                        out.points.push([0, 1, 2].map(|c| point[c] + shift[c]));
                        out.weights.push(weight);
                        out.owners.push(copy * self.atoms + owner);
                    }
                    copy += 1;
                }
            }
        }
        out
    }
}

/// One radial shell of one atom: what a task of the build reads.
struct Shell {
    atom: usize,
    radius: f64,
    weight: f64,
    degree: u32,
}

/// The radial shells of every atom of the cell with their angular degrees,
/// and the number of points they hold, after the refusals that need no
/// partition.
fn shells(cell: &Cell<'_>, settings: GridSettings) -> Result<(Vec<Shell>, usize)> {
    if let Some(atom) = cell
        .atoms()
        .iter()
        .find(|a| !REVIEWED_ELEMENTS.contains(&a.z))
    {
        return Err(QError::Unsupported {
            what: format!(
                "atomic-grid data for Z = {} in the periodic quadrature",
                atom.z
            ),
            hint: Some("the reviewed radial scales and radii cover H to Kr".into()),
        });
    }
    if settings.radial == 0 || settings.angular_degree == 0 {
        return Err(QError::InvalidInput {
            field: "gbloch.grid".into(),
            message: "a grid needs at least one radial shell and an angular degree above zero"
                .into(),
        });
    }
    let mut shells = Vec::new();
    let mut visited = 0_usize;
    for (atom, site) in cell.atoms().iter().enumerate() {
        let radial = RadialGrid::mura_knowles(settings.radial, site.z);
        for (&radius, &weight) in radial.radii.iter().zip(&radial.weights) {
            let degree = if settings.prune {
                prune_degree(settings.angular_degree, radius, site.z)
            } else {
                settings.angular_degree
            };
            visited = visited.saturating_add(rule_len(degree));
            shells.push(Shell {
                atom,
                radius,
                weight,
                degree,
            });
        }
    }
    if visited > MAX_GRID_POINTS {
        return Err(QError::Unsupported {
            what: format!("{visited} grid points per cell exceed the ceiling of {MAX_GRID_POINTS}"),
            hint: Some("use a coarser grid or a smaller cell".into()),
        });
    }
    Ok((shells, visited))
}

/// Build the periodic quadrature of `cell`.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element outside the reviewed
/// atomic-grid data (H–Kr) and for more than [`MAX_GRID_POINTS`] points,
/// [`QError::InvalidInput`] for a grid without radial shells or with an
/// angular degree of zero, and propagates memory and cancellation.
pub fn run(ctx: &Ctx, cell: &Cell<'_>, settings: GridSettings) -> Result<Grid> {
    let ctx = ctx.child("gbloch/grid");
    ctx.check_cancelled()?;
    let (shells, visited) = shells(cell, settings)?;
    // Points, weights and owners, and the per-shell lists they are folded from.
    let _memory = Reservation::new(&ctx, 2 * 40 * visited as u64)?;
    let partition = Partition::new(&ctx, cell)?;
    let mut rules: BTreeMap<u32, AngularGrid> = BTreeMap::new();
    for shell in &shells {
        rules
            .entry(shell.degree)
            .or_insert_with(|| AngularGrid::for_degree(shell.degree));
    }

    let kept: Vec<Vec<([f64; 3], f64)>> = shells
        .par_iter()
        .map(|shell| {
            ctx.check_cancelled()?;
            let centre = partition.positions[shell.atom];
            let neighbours = &partition.neighbours[shell.atom];
            let rule = &rules[&shell.degree];
            // Inside this radius the atom's cell function is exactly one and
            // every other is exactly zero.
            let alone = neighbours
                .first()
                .is_none_or(|n| n.distance * (1.0 - TRANSITION) >= 2.0 * shell.radius);
            let mut out = Vec::with_capacity(rule.len());
            for (direction, &angular) in rule.directions.iter().zip(&rule.weights) {
                let u = [direction.x, direction.y, direction.z].map(|x| shell.radius * x);
                let point = [0, 1, 2].map(|c| centre[c] + u[c]);
                let share = if alone {
                    1.0
                } else {
                    let own = cell_function(neighbours, u);
                    if own == 0.0 {
                        continue;
                    }
                    partition.normalise(own, shell.radius, point)?
                };
                let weight = shell.weight * angular * share;
                // A cell function at the very edge of its support can
                // underflow the product; such a point integrates nothing.
                if weight > 0.0 {
                    out.push((point, weight));
                }
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut grid = Grid {
        points: Vec::new(),
        weights: Vec::new(),
        owners: Vec::new(),
        atoms: cell.atoms().len(),
        settings,
        visited,
        reach: 0.0,
        support: partition.support(),
        neighbours: partition.neighbours(),
    };
    for (shell, list) in shells.iter().zip(&kept) {
        if !list.is_empty() {
            grid.reach = grid.reach.max(shell.radius);
        }
        for &(point, weight) in list {
            grid.points.push(point);
            grid.weights.push(weight);
            grid.owners.push(shell.atom);
        }
    }
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The switch is one half at the midpoint, zero and one at the edges of
    /// the interval, antisymmetric about its centre, and joins the edges with
    /// seven vanishing derivatives.
    #[test]
    fn the_switch_meets_its_end_values_smoothly() {
        assert!((switch(0.0) - 0.5).abs() < 1e-15);
        assert!(switch(TRANSITION).abs() < 1e-15);
        assert!((switch(-TRANSITION) - 1.0).abs() < 1e-15);
        // s(a − ε) = O(ε⁸).
        let ratio = switch(TRANSITION * 0.98) / switch(TRANSITION * 0.96);
        assert!((ratio - 1.0 / 256.0).abs() < 0.1 / 256.0, "{ratio}");
        for mu in [-0.5, -0.1, 0.2, 0.6] {
            assert!((switch(mu) + switch(-mu) - 1.0).abs() < 1e-15);
        }
        // Becke's value at his own μ = 0.5, here at μ = 0.5 a.
        let f = |t: f64| 0.5 * t * (3.0 - t * t);
        assert!((switch(0.5 * TRANSITION) - 0.5 * (1.0 - f(f(f(0.5))))).abs() < 1e-15);
        assert!((KAPPA - 1.64 / 0.36).abs() < 1e-14);
    }
}
