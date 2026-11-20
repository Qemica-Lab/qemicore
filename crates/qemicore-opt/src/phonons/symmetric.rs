//! Force constants from the symmetry-inequivalent displacements only.
//!
//! [`super::force_constants::compute`] displaces every primitive-cell atom
//! along every Cartesian axis, both ways: `6 N_prim` engine calls. A crystal
//! with a space group needs fewer. [`run`] takes the crystal's operations —
//! detected elsewhere, supplied here as [`Operation`]s, the type the cell
//! driver already holds them in — and makes only the displacements the group
//! cannot generate from others, then rebuilds every force constant by
//! applying the operations.
//!
//! # What an operation does to a displaced supercell
//!
//! An operation `s → W s + w` carries atom `κ` of the primitive cell onto
//! atom `g(κ)` displaced by a lattice translation `L_g(κ)`, and with it atom
//! `κ` of cell `t` onto atom `g(κ)` of cell `W t + L_g(κ)`. In the supercell
//! that is a permutation `σ_g` of the atoms, provided `W` maps the supercell
//! lattice onto itself, which is checked. With `R_g` its Cartesian rotation,
//! the energy's invariance gives
//!
//! ```text
//! Φ(σ_g(a); σ_g(b)) = R_g Φ(a; b) R_gᵀ
//! ```
//!
//! and the forces of a displaced supercell carry over to the image
//! displacement: displacing atom `a` by `u` gives forces `F_b`, so displacing
//! `σ_g(a)` by `R_g u` gives forces `R_g F_b` on `σ_g(b)`. A lattice
//! translation brings `σ_g(a)` back into the home cell.
//!
//! # Which displacements are made
//!
//! The primitive-cell atoms fall into orbits under the group. In each orbit
//! the atom of lowest index is the **representative**; only representatives
//! are displaced. For a representative `r` the operations that leave it in
//! place up to a lattice translation form its site group `S_r`. Cartesian
//! axes are taken in order `x, y, z`, and an axis is kept when its images
//! `R_g e_α` over `S_r` enlarge the span of the images of the axes already
//! kept; the walk stops when the span is three-dimensional. A kept axis is
//! displaced forward, and backward too unless some operation of `S_r`
//! reverses it (`R_g e_α = −e_α`), in which case the backward forces are
//! those of the forward displacement carried by that operation.
//!
//! An fcc crystal therefore needs one engine call where the full scheme makes
//! six, diamond one where it makes twelve, and rocksalt two where it makes
//! twelve; [`Plan`] reports both counts.
//!
//! # How the force constants are rebuilt
//!
//! The central difference of a kept axis `α` gives the row
//! `G_b(α) = Φ(0r; b)ᵀ e_α` for every supercell atom `b`, exactly as the full
//! scheme's difference does. Every operation `g` of `S_r` turns it into one
//! equation `(R_g e_α)ᵀ Φ(0r; τ_g(b)) = (R_g G_b(α))ᵀ` for the block of the
//! atom `τ_g(b)` it lands on. The equations of each block are solved in least
//! squares, `Φ = N⁻¹ Σ u (R G)ᵀ` with `N = Σ_{g,α} u uᵀ` and
//! `u = R_g e_α` — the same `3 × 3` normal matrix for every block, inverted
//! once. The other atoms of the orbit take `R X Rᵀ` from the representative
//! by the first operation that carries it onto them.
//!
//! The rows so obtained are what the full scheme's difference produces, and
//! they go through the same steps: the index-symmetry defect is measured and
//! the two triangles are averaged, the acoustic-sum defect is measured, and
//! the sum rule is imposed by the projection of
//! [`super::force_constants`]. The defects measure here what they measure
//! there, with one difference: a reduced scheme's rows already carry the
//! group, so a defect that the full scheme would show from a crystal that is
//! not quite symmetric is averaged away instead.
//!
//! # Equal to the full scheme, and when
//!
//! When the images `R_g e_α` are themselves Cartesian axes — any crystal
//! whose point group is a group of signed permutations of the Cartesian
//! axes, the cubic, tetragonal and orthorhombic ones in a standard
//! orientation — every equation is the full scheme's difference of a
//! displacement it also makes, and the two agree to round-off.
//! `tests/phonons_space_group.rs` checks `1e-10` of the largest force
//! constant for fcc, diamond and rocksalt crystals. Otherwise the reduced
//! rows are a least-squares combination of differences along other
//! directions, exact for a harmonic engine and equal to the full scheme to
//! the `O(step²)` truncation of a central difference for an anharmonic one.
//!
//! # What is not done
//!
//! The operations are not detected here, and a crystal that is only nearly
//! symmetric is not symmetrised: the operations must map every atom onto an
//! atom of its species within [`crate::cell::SYMMETRY_TOLERANCE`], and
//! [`Plan::symmetry_residual`] says by how much they miss. Displacement
//! directions other than the Cartesian axes are never tried, so a site whose
//! group would be served better by a lattice direction still gets at most
//! three Cartesian ones. The displaced supercells are not reduced by their
//! own residual symmetry; that is the engine's business, as for the full
//! scheme.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use super::force_constants::{self, Differenced, ForceConstants, Request, Sample, Settings};
use super::images::Images;
use super::lattice::{Mat3, inverse};
use super::supercell::Supercell;
use crate::cell::{Crystal, Operation, Symmetrizer};

/// Largest component of `R_g e_α + e_α` for an operation to count as
/// reversing a displacement axis, and the norm below which an image adds
/// nothing to the span of the images already kept.
pub const DIRECTION_TOLERANCE: f64 = 1e-8;

/// One displacement the reduced scheme makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Displacement {
    /// The displaced primitive-cell atom, a representative of its orbit.
    pub atom: usize,
    /// The Cartesian axis it is displaced along.
    pub axis: usize,
    /// Whether the backward displacement is evaluated. When it is not, an
    /// operation of the atom's site group reverses the axis and supplies it.
    pub backward: bool,
}

/// What the reduced scheme displaces, and what it saves.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Number of operations supplied.
    pub operations: usize,
    /// For each primitive-cell atom, the representative of its orbit.
    pub representatives: Vec<usize>,
    /// For each primitive-cell atom, the index of the first supplied
    /// operation that carries its representative onto it; the identity for
    /// a representative.
    pub carriers: Vec<usize>,
    /// The displacements made, in the order the engine sees them: atom, then
    /// axis, forward before backward.
    pub displacements: Vec<Displacement>,
    /// Engine calls of the full scheme: `6 N_prim`.
    pub full_evaluations: usize,
    /// Engine calls of this one.
    pub evaluations: usize,
    /// Largest distance, Bohr, by which an operation misses an atom of the
    /// crystal. Kept as it is: nothing here symmetrises the structure.
    pub symmetry_residual: f64,
}

/// Force constants from the reduced displacements, and the plan that made
/// them.
#[derive(Debug, Clone, PartialEq)]
pub struct Reduced {
    /// The force constants, in the form [`super::force_constants::compute`]
    /// returns; [`ForceConstants::evaluations`] is [`Plan::evaluations`].
    pub force_constants: ForceConstants,
    /// What was displaced.
    pub plan: Plan,
}

/// The checked operations, in the forms the reconstruction needs.
///
/// Shared with [`super::projector`], which applies the same operations to
/// clusters of supercell atoms.
pub(super) struct Group {
    /// Cartesian rotation of each operation.
    pub(super) rotations: Vec<Mat3>,
    /// `W`, integer, acting on fractional column vectors.
    integer: Vec<[[i64; 3]; 3]>,
    /// `g(κ)` for each operation and primitive-cell atom.
    images: Vec<Vec<usize>>,
    /// `L_g(κ)`: `W s_κ + w = s_{g(κ)} + L_g(κ)`.
    shifts: Vec<Vec<[i64; 3]>>,
    /// The operation that is the identity.
    identity: usize,
    residual: f64,
}

impl Group {
    pub(super) fn new(
        crystal: &Crystal,
        supercell: &Supercell,
        operations: &[Operation],
    ) -> Result<Self> {
        let symmetrizer = Symmetrizer::new(crystal, operations)?;
        let rotations = symmetrizer.rotations().to_vec();
        let images = symmetrizer.images().to_vec();
        let mut integer = Vec::with_capacity(operations.len());
        let mut shifts = Vec::with_capacity(operations.len());
        for (op, image) in operations.iter().zip(&images) {
            let w = op.rotation.map(|row| row.map(f64::round));
            integer.push(w.map(|row| row.map(whole)));
            let mut row = Vec::with_capacity(image.len());
            for (atom, target) in image.iter().enumerate() {
                let s = crystal.fractional[atom];
                let to = crystal.fractional[*target];
                row.push([0, 1, 2].map(|i| {
                    let moved: f64 =
                        (0..3).map(|j| w[i][j] * s[j]).sum::<f64>() + op.translation[i];
                    whole((moved - to[i]).round())
                }));
            }
            shifts.push(row);
        }
        let identity = integer
            .iter()
            .zip(&images)
            .zip(&shifts)
            .position(|((w, image), shift)| {
                *w == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                    && image.iter().enumerate().all(|(a, b)| a == *b)
                    && shift.iter().all(|l| *l == [0; 3])
            })
            .ok_or_else(|| {
                invalid(
                    "the symmetry operations do not contain the identity; supply the whole group, \
                     the identity included"
                        .into(),
                )
            })?;
        for (index, w) in integer.iter().enumerate() {
            for row in &supercell.matrix {
                let t = row.map(i64::from);
                let image = times(w, t);
                if supercell.cell_of(narrow(image)?) != 0 {
                    return Err(invalid(format!(
                        "symmetry operation {index} does not map the supercell lattice onto \
                         itself (the supercell vector {row:?} goes to {image:?}): use a supercell \
                         matrix the point group leaves invariant, such as a multiple of the \
                         identity, or supply the subgroup that does"
                    )));
                }
            }
        }
        Ok(Self {
            rotations,
            integer,
            images,
            shifts,
            identity,
            residual: symmetrizer.residual(),
        })
    }

    /// Largest distance, Bohr, by which an operation misses an atom.
    pub(super) fn residual(&self) -> f64 {
        self.residual
    }

    /// Where operation `g` followed by the lattice translation `extra` sends
    /// every supercell atom.
    pub(super) fn carry(
        &self,
        supercell: &Supercell,
        g: usize,
        extra: [i64; 3],
    ) -> Result<Vec<usize>> {
        let primitive = supercell.primitive_atoms;
        let mut out = Vec::with_capacity(supercell.atoms());
        for image in &supercell.images {
            let t = times(&self.integer[g], image.translation.map(i64::from));
            let shift = self.shifts[g][image.primitive];
            let moved = [0, 1, 2].map(|i| t[i] + shift[i] + extra[i]);
            let cell = supercell.cell_of(narrow(moved)?);
            out.push(cell * primitive + self.images[g][image.primitive]);
        }
        Ok(out)
    }
}

/// An integral `f64` of a validated operation or cell as an integer. The
/// values are small: entries of a lattice isometry, or the lattice
/// translation between two sites of a cell whose positions are finite.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the value is integral and small, see above"
)]
fn whole(x: f64) -> i64 {
    x as i64
}

/// `W t` for an integer matrix and column vector.
fn times(w: &[[i64; 3]; 3], t: [i64; 3]) -> [i64; 3] {
    [0, 1, 2].map(|i| w[i][0] * t[0] + w[i][1] * t[1] + w[i][2] * t[2])
}

fn narrow(t: [i64; 3]) -> Result<[i32; 3]> {
    let mut out = [0; 3];
    for (o, x) in out.iter_mut().zip(t) {
        *o = i32::try_from(x).map_err(|_| internal("a lattice translation overflows"))?;
    }
    Ok(out)
}

/// Column `axis` of `m`: the image of a Cartesian axis.
fn column(m: &Mat3, axis: usize) -> [f64; 3] {
    [m[0][axis], m[1][axis], m[2][axis]]
}

fn apply(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// `R X Rᵀ`.
fn congruence(r: &Mat3, x: &Mat3) -> Mat3 {
    let mut rx = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rx[i][j] = (0..3).map(|k| r[i][k] * x[k][j]).sum();
        }
    }
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| rx[i][k] * r[j][k]).sum();
        }
    }
    out
}

/// The site group of `atom`: the operations that leave it in place up to a
/// lattice translation.
fn site_group(group: &Group, atom: usize) -> Vec<usize> {
    (0..group.images.len())
        .filter(|g| group.images[*g][atom] == atom)
        .collect()
}

/// The axes kept for one representative, and whether each needs its
/// backward displacement.
fn axes(group: &Group, site: &[usize]) -> Vec<(usize, bool)> {
    let mut basis: Vec<[f64; 3]> = Vec::new();
    let mut kept = Vec::new();
    for axis in 0..3 {
        if basis.len() == 3 {
            break;
        }
        let before = basis.len();
        for g in site {
            let mut v = column(&group.rotations[*g], axis);
            for b in &basis {
                let overlap = v[0] * b[0] + v[1] * b[1] + v[2] * b[2];
                for i in 0..3 {
                    v[i] -= overlap * b[i];
                }
            }
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if norm > DIRECTION_TOLERANCE {
                basis.push(v.map(|x| x / norm));
                if basis.len() == 3 {
                    break;
                }
            }
        }
        if basis.len() > before {
            let reversed = site.iter().any(|g| {
                let image = column(&group.rotations[*g], axis);
                (0..3).all(|i| {
                    let unit = if i == axis { 1.0 } else { 0.0 };
                    (image[i] + unit).abs() <= DIRECTION_TOLERANCE
                })
            });
            kept.push((axis, !reversed));
        }
    }
    kept
}

/// The plan of a checked group.
fn make_plan(group: &Group, primitive: usize) -> Plan {
    let mut representatives = vec![usize::MAX; primitive];
    let mut carriers = vec![usize::MAX; primitive];
    let mut displacements = Vec::new();
    for atom in 0..primitive {
        if representatives[atom] != usize::MAX {
            continue;
        }
        representatives[atom] = atom;
        carriers[atom] = group.identity;
        for (g, image) in group.images.iter().enumerate() {
            let target = image[atom];
            if representatives[target] == usize::MAX {
                representatives[target] = atom;
                carriers[target] = g;
            }
        }
        for (axis, backward) in axes(group, &site_group(group, atom)) {
            displacements.push(Displacement {
                atom,
                axis,
                backward,
            });
        }
    }
    let evaluations = displacements
        .iter()
        .map(|d| 1 + usize::from(d.backward))
        .sum();
    Plan {
        operations: group.rotations.len(),
        representatives,
        carriers,
        displacements,
        full_evaluations: 6 * primitive,
        evaluations,
        symmetry_residual: group.residual,
    }
}

/// What [`run`] would displace, without calling an engine.
///
/// # Errors
/// [`QError::InvalidInput`] for a crystal or supercell matrix
/// [`Supercell::new`] refuses, and for operations that [`Symmetrizer::new`]
/// refuses, that leave out the identity, or that do not map the supercell
/// lattice onto itself.
pub fn plan(crystal: &Crystal, settings: &Settings, operations: &[Operation]) -> Result<Plan> {
    let supercell = Supercell::new(crystal, settings.supercell)?;
    let group = Group::new(crystal, &supercell, operations)?;
    Ok(make_plan(&group, supercell.primitive_atoms))
}

/// Bytes [`run`] reserves: the forces of every evaluation, three tables of
/// home-cell force constants, one atom map, and the image and cell tables.
#[must_use]
pub fn workspace_bytes(primitive_atoms: usize, supercell_atoms: usize, evaluations: usize) -> u64 {
    let (p, n, e) = (
        primitive_atoms as u64,
        supercell_atoms as u64,
        evaluations as u64,
    );
    let cells = n / p.max(1);
    24 * n * (e + 2) + 3 * 72 * p * n + 8 * n + 64 * p * n + 8 * cells * cells
}

/// Force constants of a crystal from its symmetry-inequivalent displacements.
///
/// `operations` must be the crystal's whole space group, or a subgroup of it,
/// identity included, each mapping the supercell lattice onto itself. The
/// engine `forces` has the contract of [`super::force_constants::compute`]
/// and is called [`Plan::evaluations`] times, with requests of the same form;
/// only the representative atoms are ever displaced.
///
/// # Errors
/// Those of [`plan`]; [`QError::InvalidInput`] for masses or a step that
/// [`super::force_constants::compute`] would refuse and for forces of the
/// wrong length; [`QError::Numeric`] for a non-finite energy, force or force
/// constant; [`QError::MemoryExceeded`] before any evaluation when
/// [`workspace_bytes`] does not fit; [`QError::Cancelled`]; and whatever the
/// engine returns.
pub fn run<F>(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    operations: &[Operation],
    forces: F,
) -> Result<Reduced>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    ctx.check_cancelled()?;
    let supercell = Supercell::new(crystal, settings.supercell)?;
    let primitive = supercell.primitive_atoms;
    force_constants::check_masses(masses, primitive)?;
    crate::hessian::validate_stencil(&force_constants::carrier(&supercell)?, settings.step)?;
    let group = Group::new(crystal, &supercell, operations)?;
    let plan = make_plan(&group, primitive);
    let atoms = supercell.atoms();
    let _workspace = Reservation::new(ctx, workspace_bytes(primitive, atoms, plan.evaluations))?;
    let stage = ctx.stage("phonons");
    let ctx = &*stage;

    let images = Images::new(&supercell)?;
    let to_fractional = inverse(&supercell.lattice)
        .ok_or_else(|| internal("the supercell lattice of a validated crystal is singular"))?;
    let step = settings.step;

    // Engine calls, in plan order.
    let mut samples: Vec<(Sample, Option<Sample>)> = Vec::with_capacity(plan.displacements.len());
    for (done, displacement) in plan.displacements.iter().enumerate() {
        ctx.check_cancelled()?;
        let which = [displacement.atom, displacement.axis];
        let forward = checked(force_constants::displaced(
            ctx,
            &supercell,
            &to_fractional,
            &forces,
            which,
            step,
        )?)?;
        let backward = if displacement.backward {
            Some(checked(force_constants::displaced(
                ctx,
                &supercell,
                &to_fractional,
                &forces,
                which,
                -step,
            )?)?)
        } else {
            None
        };
        samples.push((forward, backward));
        ctx.progress(
            Some(u64::try_from(done + 1).unwrap_or(u64::MAX)),
            None,
            Some((done + 1) as f64 / plan.displacements.len() as f64),
        );
    }

    // Rows Φ(0κ; b) of every primitive-cell atom, before index symmetry.
    let mut raw = vec![[[0.0; 3]; 3]; primitive * atoms];
    let mut residual_force = 0.0_f64;
    for representative in 0..primitive {
        if plan.representatives[representative] != representative {
            continue;
        }
        ctx.check_cancelled()?;
        let force = rebuild(
            &group,
            &supercell,
            &plan,
            &samples,
            representative,
            step,
            &mut raw,
        )?;
        residual_force = residual_force.max(force);
    }

    let (values, index_symmetry_defect, acoustic_sum_defect) = symmetrise(&supercell, &raw)?;
    ctx.check_cancelled()?;
    let force_constants = force_constants::finish(
        Differenced {
            supercell,
            images,
            values,
            index_symmetry_defect,
            acoustic_sum_defect,
            residual_force,
            evaluations: plan.evaluations,
        },
        crystal,
        masses,
        settings,
    );
    Ok(Reduced {
        force_constants,
        plan,
    })
}

/// Rebuild the rows of one orbit from its representative's displacements;
/// returns the largest mean force of a displaced pair.
fn rebuild(
    group: &Group,
    supercell: &Supercell,
    plan: &Plan,
    samples: &[(Sample, Option<Sample>)],
    representative: usize,
    step: f64,
    raw: &mut [Mat3],
) -> Result<f64> {
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let mut residual_force = 0.0_f64;
    let site = site_group(group, representative);
    let maps = site
        .iter()
        .map(|g| {
            let back = group.shifts[*g][representative].map(|x| -x);
            group.carry(supercell, *g, back)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut normal = [[0.0; 3]; 3];
    let mut sums = vec![[[0.0; 3]; 3]; atoms];
    for (displacement, (forward, backward)) in plan
        .displacements
        .iter()
        .zip(samples)
        .filter(|(d, _)| d.atom == representative)
    {
        let axis = displacement.axis;
        let backward = match backward {
            Some(sample) => sample.forces.clone(),
            None => reversed(group, &site, &maps, axis, &forward.forces)?,
        };
        // The full scheme's difference, `(g₊ − g₋)/2h` with `g = −F`.
        let rows: Vec<[f64; 3]> = forward
            .forces
            .iter()
            .zip(&backward)
            .map(|(plus, minus)| {
                [0, 1, 2].map(|beta| ((-plus[beta]) - (-minus[beta])) / (2.0 * step))
            })
            .collect();
        for (plus, minus) in forward.forces.iter().zip(&backward) {
            for beta in 0..3 {
                residual_force = residual_force.max((0.5 * (plus[beta] + minus[beta])).abs());
            }
        }
        for (g, map) in site.iter().zip(&maps) {
            let rotation = &group.rotations[*g];
            let u = column(rotation, axis);
            for i in 0..3 {
                for j in 0..3 {
                    normal[i][j] += u[i] * u[j];
                }
            }
            for (b, row) in rows.iter().enumerate() {
                let rhs = apply(rotation, *row);
                let block = &mut sums[map[b]];
                for i in 0..3 {
                    for j in 0..3 {
                        block[i][j] += u[i] * rhs[j];
                    }
                }
            }
        }
    }
    let solve = inverse(&normal)
        .ok_or_else(|| internal("the kept displacement axes do not span three dimensions"))?;
    let solved: Vec<Mat3> = sums
        .iter()
        .map(|sum| {
            let mut x = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    x[i][j] = (0..3).map(|k| solve[i][k] * sum[k][j]).sum();
                }
            }
            x
        })
        .collect();
    for member in 0..primitive {
        if plan.representatives[member] != representative {
            continue;
        }
        if member == representative {
            raw[member * atoms..(member + 1) * atoms].copy_from_slice(&solved);
            continue;
        }
        let g = plan.carriers[member];
        let back = group.shifts[g][representative].map(|x| -x);
        let map = group.carry(supercell, g, back)?;
        let rotation = &group.rotations[g];
        for (b, x) in solved.iter().enumerate() {
            raw[member * atoms + map[b]] = congruence(rotation, x);
        }
    }
    Ok(residual_force)
}

/// A sample with finite numbers, or the numerical error.
fn checked(sample: Sample) -> Result<Sample> {
    if !sample.energy.is_finite() || sample.forces.iter().flatten().any(|f| !f.is_finite()) {
        return Err(QError::Numeric {
            operation: "phonon displacement".into(),
            message: "the engine returned a non-finite energy or force".into(),
        });
    }
    Ok(sample)
}

/// The backward forces of `axis`, carried from the forward ones by the first
/// operation of the site group that reverses it.
fn reversed(
    group: &Group,
    site: &[usize],
    maps: &[Vec<usize>],
    axis: usize,
    forward: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>> {
    let (g, map) = site
        .iter()
        .zip(maps)
        .find(|(g, _)| {
            let image = column(&group.rotations[**g], axis);
            (0..3).all(|i| {
                let unit = if i == axis { 1.0 } else { 0.0 };
                (image[i] + unit).abs() <= DIRECTION_TOLERANCE
            })
        })
        .ok_or_else(|| {
            internal("no operation reverses an axis planned without its backward step")
        })?;
    let rotation = &group.rotations[*g];
    let mut out = vec![[0.0; 3]; forward.len()];
    for (b, force) in forward.iter().enumerate() {
        out[map[b]] = apply(rotation, *force);
    }
    Ok(out)
}

/// The index-symmetry defect, the averaged home rows and the acoustic-sum
/// defect of the averaged rows, as [`crate::hessian::build`] measures them
/// on the whole supercell: every row of another cell is a translated home
/// row, so the home rows see every pair.
fn symmetrise(supercell: &Supercell, raw: &[Mat3]) -> Result<(Vec<f64>, f64, f64)> {
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let back: Vec<usize> = supercell
        .translations
        .iter()
        .map(|t| supercell.cell_of(t.map(|x| -x)))
        .collect();
    let mut values = vec![0.0; 9 * primitive * atoms];
    let mut asymmetry = 0.0_f64;
    for home in 0..primitive {
        for (other, image) in supercell.images.iter().enumerate() {
            let partner = &raw[image.primitive * atoms + back[image.cell] * primitive + home];
            let block = &raw[home * atoms + other];
            for alpha in 0..3 {
                for beta in 0..3 {
                    let (a, b) = (block[alpha][beta], partner[beta][alpha]);
                    let mean = 0.5 * (a + b);
                    if !mean.is_finite() {
                        return Err(QError::Numeric {
                            operation: "phonon force constants".into(),
                            message: "non-finite force constant".into(),
                        });
                    }
                    asymmetry = asymmetry.max((a - b).abs());
                    values[9 * (home * atoms + other) + 3 * alpha + beta] = mean;
                }
            }
        }
    }
    let mut residual = 0.0_f64;
    for home in 0..primitive {
        for alpha in 0..3 {
            for beta in 0..3 {
                let sum: f64 = (0..atoms)
                    .map(|other| values[9 * (home * atoms + other) + 3 * alpha + beta])
                    .sum();
                residual = residual.max(sum.abs());
            }
        }
    }
    Ok((values, asymmetry, residual))
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.symmetry".into(),
        message,
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "phonons::symmetric".into(),
        message: message.into(),
    }
}
