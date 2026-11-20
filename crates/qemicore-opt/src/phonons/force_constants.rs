//! Interatomic force constants by finite displacement in a supercell.
//!
//! # The differencing is [`crate::hessian::build`]
//!
//! Nothing here differences a force. The supercell is handed to
//! [`crate::hessian::build`] as a *carrier* [`Molecule`] holding the Cartesian
//! positions of its atoms, and `build` does what it does for a molecule:
//! validates the stencil, displaces every coordinate by `±step`, takes the
//! central difference of the gradient, measures the asymmetry of the result,
//! symmetrises it, and measures the sum of each row. Nothing in `build` is
//! specific to an isolated molecule — it does not recentre, align or project
//! rotations, and the one invariance it measures is translation, which a
//! crystal has too — so the adapter is exact and `hessian.rs` is unchanged.
//!
//! The carrier's atoms are helium. `build` copies atomic numbers and never
//! reads them, and [`Molecule::new`] checks only that the electron count
//! matches the multiplicity, which an even number of electrons per atom
//! always does. No electronic meaning attaches to the carrier.
//!
//! # Only the home cell is displaced
//!
//! `build` asks for the gradient with each of the `3 N_super` coordinates
//! displaced. The closure it is given answers every request from `6 N_prim`
//! engine calls: displacing atom `κ` of cell `l` is the displacement of atom
//! `κ` of the home cell carried along by the lattice translation `R_l`, so the
//! forces are the home-cell ones with every atom's cell shifted by `−l`. That
//! permutation is exact for a periodic supercell, and it is the only use made
//! of translational symmetry. The engine sees the home-cell displacements
//! only, first, in the order atom, axis, `+` then `−`.
//!
//! What `build` then measures means, for the crystal:
//!
//! - its **asymmetry** is the largest violation of the index symmetry
//!   `Φ_αβ(0κ; lκ′) = Φ_βα(lκ′; 0κ)` in the differenced force constants — the
//!   two sides come from displacing different atoms — and its symmetrisation
//!   enforces that symmetry;
//! - its **translational residual** is the largest violation of the acoustic
//!   sum rule `Σ_lκ′ Φ_αβ(0κ; lκ′) = 0` in the symmetrised force constants.
//!
//! # The acoustic sum rule is then imposed, by a stated projection
//!
//! With `P = 1 − Σ_β t_β t_βᵀ` the projector that removes the three uniform
//! translations `t_β` of the supercell, the force constants are replaced by
//! `P Φ P`. Element by element, with `r_κ = Σ_lκ′ Φ(0κ; lκ′)` the `3 × 3` sum
//! of a row, `N` the number of supercell atoms and `R` the sum of all rows:
//!
//! ```text
//! Φ(0κ; lκ′)  ←  Φ(0κ; lκ′) − (r_κ + r_κ′ᵀ)/N + R/N²
//! ```
//!
//! This is the index-symmetric matrix obeying the sum rule that is nearest to
//! the differenced one in the Frobenius norm. The defect of a row is spread
//! evenly over that row and its transpose, so no single force constant — the
//! self term least of all — absorbs it; the price is a change of order
//! `defect / N` in every force constant, long-ranged ones included. The
//! largest change made is returned as
//! [`ForceConstants::acoustic_sum_correction`]. Subtracting the defect from
//! the self term alone, the other common scheme, was not used because it does
//! not preserve the index symmetry unless the defect is itself symmetric.
//!
//! [`Settings::correct_acoustic_sum`] switches the projection off. That is
//! right for a model that is deliberately not translation invariant — atoms
//! tied to their sites — whose defect is its physics.

use std::cell::{Cell, RefCell};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::{Atom, Molecule, Point};
use qemicore_tensor::workspace::Reservation;

use super::images::Images;
use super::lattice::{Mat3, inverse};
use super::supercell::{Supercell, diagonal_matrix};
use crate::cell::Crystal;

/// Default displacement, Bohr: the molecular Hessian's, for its reasons.
pub const DEFAULT_STEP: f64 = crate::hessian::DEFAULT_STEP;
/// Relative size, against the largest force constant, of a force constant at
/// or beyond the supercell's inscribed radius above which
/// [`Truncation::warning`] speaks.
pub const BOUNDARY_THRESHOLD: f64 = 1e-3;

/// What to displace and how.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Supercell matrix: rows are the supercell vectors in primitive ones.
    /// No default.
    pub supercell: [[i32; 3]; 3],
    /// Displacement, Bohr.
    pub step: f64,
    /// Whether the acoustic sum rule is imposed by the translation projection
    /// described in the module documentation. The defect is measured and
    /// reported either way.
    pub correct_acoustic_sum: bool,
}

impl Settings {
    /// The defaults for a supercell matrix: [`DEFAULT_STEP`], sum rule imposed.
    #[must_use]
    pub fn new(supercell: [[i32; 3]; 3]) -> Self {
        Self {
            supercell,
            step: DEFAULT_STEP,
            correct_acoustic_sum: true,
        }
    }

    /// The defaults for an `n₁ × n₂ × n₃` supercell.
    #[must_use]
    pub fn diagonal(repeats: [u32; 3]) -> Self {
        Self::new(diagonal_matrix(repeats))
    }
}

/// The supercell geometry an engine is asked for forces at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request<'a> {
    /// Supercell lattice vectors as rows, Bohr. The same for every request.
    pub lattice: [[f64; 3]; 3],
    /// Fractional positions in the supercell, in the atom order of
    /// [`Supercell`]: cell by cell, primitive order within a cell, home cell
    /// first. Not wrapped.
    pub fractional: &'a [[f64; 3]],
    /// The displaced atom: an index into the primitive cell, which is also
    /// its index in `fractional`.
    pub atom: usize,
    /// Cartesian axis of the displacement.
    pub axis: usize,
    /// Signed displacement along that axis, Bohr.
    pub displacement: f64,
}

/// What the engine returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Energy of the supercell, Hartree. With smearing, the free energy the
    /// forces are derivatives of. Checked to be finite and otherwise unused.
    pub energy: f64,
    /// Forces `−∂E/∂r` on every supercell atom, Cartesian, Hartree per Bohr,
    /// in the order of [`Request::fractional`].
    pub forces: Vec<[f64; 3]>,
}

/// What the supercell can say about its own adequacy.
///
/// A supercell is large enough when the force constants have decayed to
/// nothing at half its shortest lattice vector — the radius of the sphere
/// inside its Wigner–Seitz cell. That cannot be verified from inside: a force
/// constant of the supercell is the sum over all periodic images of the
/// crystal's, and a long-ranged interaction folded back is indistinguishable
/// from a short-ranged one. What can be measured is whether the force
/// constants the supercell *does* resolve at and beyond that radius are small.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Truncation {
    /// Half the length of the shortest supercell vector, Bohr.
    pub inscribed_radius: f64,
    /// Largest absolute force constant, Hartree per Bohr².
    pub largest: f64,
    /// Largest absolute force constant between atoms whose nearest separation
    /// is at or beyond the inscribed radius; `None` when the supercell holds
    /// no such pair, so that there is nothing to measure.
    pub boundary: Option<f64>,
    /// [`BOUNDARY_THRESHOLD`], the relative size above which it is a warning.
    pub threshold: f64,
}

impl Truncation {
    /// The warning to attach to a result, or `None` when the force constants
    /// at the boundary are below the threshold.
    ///
    /// A supercell with no pair at the boundary also warns: there the
    /// criterion could not be applied at all. Silence is not a certificate
    /// either way — see the type's documentation.
    #[must_use]
    pub fn warning(&self) -> Option<String> {
        match self.boundary {
            None => Some(format!(
                "no atom pair of the supercell is separated by its inscribed radius of {:.4} Bohr \
                 or more, so the decay of the force constants could not be checked; compare with \
                 a larger supercell",
                self.inscribed_radius
            )),
            Some(boundary) if boundary > self.threshold * self.largest => Some(format!(
                "a force constant of {boundary:.3e} Hartree/Bohr^2, {:.3e} of the largest, couples \
                 atoms at or beyond the supercell's inscribed radius of {:.4} Bohr (threshold \
                 {:.0e}): the interaction range is not contained in the supercell and \
                 frequencies away from the commensurate wave vectors are not converged",
                boundary / self.largest,
                self.inscribed_radius,
                self.threshold
            )),
            Some(_) => None,
        }
    }
}

/// The force constants `Φ_αβ(0κ; lκ′)` of a crystal, as a supercell resolves
/// them.
#[derive(Debug, Clone, PartialEq)]
pub struct ForceConstants {
    /// The supercell they were differenced in.
    pub supercell: Supercell,
    /// Fractional positions of the primitive cell, as given.
    pub primitive_fractional: Vec<[f64; 3]>,
    /// Masses of the primitive-cell atoms, unified atomic mass units.
    pub masses: Vec<f64>,
    /// Displacement used, Bohr.
    pub step: f64,
    /// Largest `|Φ_αβ(0κ; lκ′) − Φ_βα(lκ′; 0κ)|` before symmetrisation,
    /// Hartree per Bohr²: [`crate::hessian::Hessian::asymmetry`] of the
    /// supercell. Round-off of the forces and the `O(step²)` truncation of
    /// the central difference together; it diagnoses disagreement and bounds
    /// nothing.
    pub index_symmetry_defect: f64,
    /// Largest `|Σ_lκ′ Φ_αβ(0κ; lκ′)|` after symmetrisation and before any
    /// correction, Hartree per Bohr²:
    /// [`crate::hessian::Hessian::translational_residual`] of the supercell.
    pub acoustic_sum_defect: f64,
    /// Whether the translation projection was applied.
    pub acoustic_sum_corrected: bool,
    /// Largest change the projection made to any force constant, Hartree per
    /// Bohr²; zero when it was not applied.
    pub acoustic_sum_correction: f64,
    /// Largest `|Σ_lκ′ Φ_αβ(0κ; lκ′)|` of the force constants held here.
    pub acoustic_sum_residual: f64,
    /// Largest component of the mean of the two forces of a displaced pair,
    /// Hartree per Bohr: the force at the undisplaced structure to
    /// `O(step²)`, which costs no evaluation. Phonons are defined at a
    /// structure where this vanishes; it is reported, not judged.
    pub residual_force: f64,
    /// What the supercell can say about its own adequacy.
    pub truncation: Truncation,
    /// Engine calls made: `6 N_prim`, or the smaller number of
    /// [`super::symmetric::Plan::evaluations`] when the displacements were
    /// reduced by the crystal's symmetry.
    pub evaluations: usize,
    /// What these force constants do not contain.
    pub omitted: Vec<String>,
    /// `[home][atom][α][β]`, Hartree per Bohr².
    values: Vec<f64>,
    images: Images,
}

impl ForceConstants {
    /// Atoms in the primitive cell.
    #[must_use]
    pub fn primitive_atoms(&self) -> usize {
        self.supercell.primitive_atoms
    }

    /// `Φ_αβ(0κ; b)` as `[α][β]`, Hartree per Bohr², for the primitive-cell
    /// atom `home` and the supercell atom `other`.
    ///
    /// # Panics
    /// When either index is out of range.
    #[must_use]
    pub fn block(&self, home: usize, other: usize) -> [[f64; 3]; 3] {
        assert!(home < self.primitive_atoms() && other < self.supercell.atoms());
        let start = 9 * (home * self.supercell.atoms() + other);
        let mut out = [[0.0; 3]; 3];
        for (alpha, row) in out.iter_mut().enumerate() {
            row.copy_from_slice(&self.values[start + 3 * alpha..start + 3 * alpha + 3]);
        }
        out
    }

    /// The lattice translations, in primitive vectors, of the nearest images
    /// the pair's force constant is shared among with equal weights.
    ///
    /// # Panics
    /// When either index is out of range.
    #[must_use]
    pub fn images(&self, home: usize, other: usize) -> &[[i32; 3]] {
        assert!(home < self.primitive_atoms() && other < self.supercell.atoms());
        self.images.of(home, other)
    }

    /// Length of the pair's nearest separation, Bohr.
    ///
    /// # Panics
    /// When either index is out of range.
    #[must_use]
    pub fn distance(&self, home: usize, other: usize) -> f64 {
        assert!(home < self.primitive_atoms() && other < self.supercell.atoms());
        self.images.distance(home, other)
    }
}

/// Bytes [`compute`] reserves: the two dense `3N × 3N` matrices
/// [`crate::hessian::build`] holds, the forces of the `6 N_prim` displaced
/// supercells, the force constants kept, and the image and cell tables.
#[must_use]
pub fn workspace_bytes(primitive_atoms: usize, supercell_atoms: usize) -> u64 {
    let (p, n) = (primitive_atoms as u64, supercell_atoms as u64);
    let cells = n / p.max(1);
    2 * 8 * (3 * n) * (3 * n) + 8 * (18 + 9) * p * n + 64 * p * n + 8 * cells * cells
}

/// Difference the force constants of a crystal in a supercell.
///
/// `forces` is called `6 N_prim` times, once for each primitive-cell atom
/// displaced by `±step` along each Cartesian axis in the supercell, and must
/// return the forces on every supercell atom. It must rebuild everything that
/// depends on the geometry; a warm start from the previous call is its own
/// business.
///
/// The crystal is taken as it is: whether it is relaxed is the caller's
/// responsibility, and [`ForceConstants::residual_force`] reports what the
/// displaced pairs imply about it.
///
/// # Errors
/// [`QError::InvalidInput`] for a crystal, masses, supercell matrix or step
/// that cannot be used, and for forces of the wrong length;
/// [`QError::Numeric`] for non-finite energies or forces;
/// [`QError::MemoryExceeded`] before any evaluation when
/// [`workspace_bytes`] does not fit; [`QError::Cancelled`]; and whatever the
/// engine returns.
pub fn compute<F>(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    forces: F,
) -> Result<ForceConstants>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    ctx.check_cancelled()?;
    let supercell = Supercell::new(crystal, settings.supercell)?;
    let primitive = supercell.primitive_atoms;
    check_masses(masses, primitive)?;
    let atoms = supercell.atoms();
    let _workspace = Reservation::new(ctx, workspace_bytes(primitive, atoms))?;
    let stage = ctx.stage("phonons");
    let ctx = &*stage;

    let images = Images::new(&supercell)?;
    let carrier = carrier(&supercell)?;
    let displacements = Displacements::new(&supercell, settings.step, forces)?;
    let hessian = crate::hessian::build(ctx, &carrier, settings.step, |ctx, displaced| {
        displacements.gradient(ctx, displaced)
    })?;

    let mut values = vec![0.0; 9 * primitive * atoms];
    for home in 0..primitive {
        for other in 0..atoms {
            for alpha in 0..3 {
                for beta in 0..3 {
                    values[9 * (home * atoms + other) + 3 * alpha + beta] =
                        hessian.matrix.get(3 * home + alpha, 3 * other + beta);
                }
            }
        }
    }
    let residual_force = displacements.residual_force();
    let evaluations = displacements.evaluations.get();
    drop(displacements);
    ctx.check_cancelled()?;

    Ok(finish(
        Differenced {
            supercell,
            images,
            values,
            index_symmetry_defect: hessian.asymmetry,
            acoustic_sum_defect: hessian.translational_residual,
            residual_force,
            evaluations,
        },
        crystal,
        masses,
        settings,
    ))
}

/// Refuse masses that are not one finite value per primitive-cell atom.
pub(super) fn check_masses(masses: &[f64], primitive: usize) -> Result<()> {
    if masses.len() != primitive
        || masses
            .iter()
            .any(|m| !m.is_finite() || !(1e-6..=1e6).contains(m))
    {
        return Err(QError::InvalidInput {
            field: "phonons.masses".into(),
            message: format!(
                "provide one finite mass per primitive-cell atom ({primitive}), each in \
                 1e-6..=1e6 u"
            ),
        });
    }
    Ok(())
}

/// Index-symmetric force constants of the home cell, as a differencing route
/// hands them over before the sum rule is imposed.
pub(super) struct Differenced {
    pub(super) supercell: Supercell,
    pub(super) images: Images,
    /// `[home][atom][α][β]`, symmetrised, Hartree per Bohr².
    pub(super) values: Vec<f64>,
    pub(super) index_symmetry_defect: f64,
    pub(super) acoustic_sum_defect: f64,
    pub(super) residual_force: f64,
    pub(super) evaluations: usize,
}

/// Impose the sum rule if asked, and measure what is left.
pub(super) fn finish(
    differenced: Differenced,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
) -> ForceConstants {
    let Differenced {
        supercell,
        images,
        mut values,
        index_symmetry_defect,
        acoustic_sum_defect,
        residual_force,
        evaluations,
    } = differenced;
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let acoustic_sum_correction = if settings.correct_acoustic_sum {
        project_translations(&supercell, &mut values)
    } else {
        0.0
    };
    let acoustic_sum_residual = row_sums(primitive, atoms, &values)
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    ForceConstants {
        truncation: truncation(&images, primitive, atoms, &values),
        residual_force,
        evaluations,
        supercell,
        primitive_fractional: crystal.fractional.clone(),
        masses: masses.to_vec(),
        step: settings.step,
        index_symmetry_defect,
        acoustic_sum_defect,
        acoustic_sum_corrected: settings.correct_acoustic_sum,
        acoustic_sum_correction,
        acoustic_sum_residual,
        omitted: super::omitted(),
        values,
        images,
    }
}

/// Force constants a fit produced: index-symmetric by construction, and on
/// the sum rule when the fit imposed it.
pub(super) struct Fitted {
    pub(super) supercell: Supercell,
    pub(super) images: Images,
    /// `[home][atom][α][β]`, Hartree per Bohr².
    pub(super) values: Vec<f64>,
    /// The step or amplitude recorded as [`ForceConstants::step`], Bohr.
    pub(super) step: f64,
    /// The sum-rule defect of the fit made without the sum rule.
    pub(super) acoustic_sum_defect: f64,
    /// Whether the sum rule was part of the fit.
    pub(super) acoustic_sum_corrected: bool,
    /// Largest change imposing it made against that fit.
    pub(super) acoustic_sum_correction: f64,
    pub(super) residual_force: f64,
    pub(super) evaluations: usize,
}

/// The [`ForceConstants`] of a fit; nothing is projected again.
pub(super) fn assemble(fitted: Fitted, crystal: &Crystal, masses: &[f64]) -> ForceConstants {
    let Fitted {
        supercell,
        images,
        values,
        step,
        acoustic_sum_defect,
        acoustic_sum_corrected,
        acoustic_sum_correction,
        residual_force,
        evaluations,
    } = fitted;
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let acoustic_sum_residual = row_sums(primitive, atoms, &values)
        .iter()
        .flatten()
        .flatten()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    ForceConstants {
        truncation: truncation(&images, primitive, atoms, &values),
        residual_force,
        evaluations,
        supercell,
        primitive_fractional: crystal.fractional.clone(),
        masses: masses.to_vec(),
        step,
        index_symmetry_defect: 0.0,
        acoustic_sum_defect,
        acoustic_sum_corrected,
        acoustic_sum_correction,
        acoustic_sum_residual,
        omitted: super::omitted(),
        values,
        images,
    }
}

impl ForceConstants {
    /// The home-cell force constants `[home][atom][α][β]`, Hartree per Bohr².
    pub(super) fn values(&self) -> &[f64] {
        &self.values
    }

    /// The same force constants with the home rows replaced; the
    /// diagnostics of the sum rule and of the truncation are measured again
    /// and the rest kept.
    pub(super) fn with_values(&self, values: Vec<f64>) -> Self {
        let primitive = self.supercell.primitive_atoms;
        let atoms = self.supercell.atoms();
        let acoustic_sum_residual = row_sums(primitive, atoms, &values)
            .iter()
            .flatten()
            .flatten()
            .fold(0.0_f64, |m, x| m.max(x.abs()));
        Self {
            truncation: truncation(&self.images, primitive, atoms, &values),
            acoustic_sum_residual,
            values,
            ..self.clone()
        }
    }
}

/// The supercell as the molecule [`crate::hessian::build`] displaces.
pub(super) fn carrier(supercell: &Supercell) -> Result<Molecule> {
    let atoms = supercell
        .cartesian
        .iter()
        .map(|r| Atom::new("He", Point::bohr(r[0], r[1], r[2])))
        .collect::<Result<Vec<_>>>()?;
    Molecule::new(atoms, 0, 1)
}

/// The closure [`crate::hessian::build`] is given: every displaced supercell
/// answered from the home-cell displacements.
struct Displacements<'a, F> {
    supercell: &'a Supercell,
    to_fractional: Mat3,
    step: f64,
    engine: F,
    /// `[c][m]`: the cell of `translation[m] − translation[c]`.
    relative: Vec<usize>,
    /// `[(κ, axis)][+, −]`, filled as the engine is called.
    samples: RefCell<Vec<Option<Sample>>>,
    evaluations: Cell<usize>,
}

impl<'a, F> Displacements<'a, F>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    fn new(supercell: &'a Supercell, step: f64, engine: F) -> Result<Self> {
        let to_fractional = inverse(&supercell.lattice)
            .ok_or_else(|| internal("the supercell lattice of a validated crystal is singular"))?;
        let cells = supercell.cells();
        let mut relative = Vec::with_capacity(cells * cells);
        for from in &supercell.translations {
            for to in &supercell.translations {
                relative.push(supercell.cell_of([0, 1, 2].map(|i| to[i] - from[i])));
            }
        }
        Ok(Self {
            supercell,
            to_fractional,
            step,
            engine,
            relative,
            samples: RefCell::new(vec![None; 6 * supercell.primitive_atoms]),
            evaluations: Cell::new(0),
        })
    }

    /// Energy and gradient of the carrier with one coordinate displaced.
    fn gradient(&self, ctx: &Ctx, displaced: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
        let (atom, axis, forward) = self.locate(displaced)?;
        let moved = self.supercell.images[atom];
        let slot = 2 * (3 * moved.primitive + axis) + usize::from(!forward);
        if self.samples.borrow()[slot].is_none() {
            let delta = if forward { self.step } else { -self.step };
            let sample = self.evaluate(ctx, moved.primitive, axis, delta)?;
            self.samples.borrow_mut()[slot] = Some(sample);
        }
        let samples = self.samples.borrow();
        let sample = samples[slot]
            .as_ref()
            .ok_or_else(|| internal("a displaced sample vanished"))?;
        // The displacement of atom κ in cell c is the home-cell displacement
        // translated by R_c, so the force on (m, κ′) is the home-cell force on
        // (m − c, κ′).
        let cells = self.supercell.cells();
        let primitive = self.supercell.primitive_atoms;
        let gradient = self
            .supercell
            .images
            .iter()
            .map(|target| {
                let source = self.relative[moved.cell * cells + target.cell];
                sample.forces[source * primitive + target.primitive].map(|f| -f)
            })
            .collect();
        Ok((sample.energy, gradient))
    }

    /// Which coordinate of the carrier was displaced, and whether forward.
    fn locate(&self, displaced: &Molecule) -> Result<(usize, usize, bool)> {
        let mut found = None;
        for (atom, (moved, reference)) in displaced
            .atoms
            .iter()
            .zip(&self.supercell.cartesian)
            .enumerate()
        {
            let position = [moved.position.x, moved.position.y, moved.position.z];
            for axis in 0..3 {
                if position[axis].to_bits() != reference[axis].to_bits() {
                    if found.is_some() {
                        return Err(internal("more than one coordinate was displaced at once"));
                    }
                    found = Some((atom, axis, position[axis] > reference[axis]));
                }
            }
        }
        found.ok_or_else(|| internal("no coordinate was displaced"))
    }

    /// One engine call: the home-cell atom `primitive` moved by `delta`.
    fn evaluate(&self, ctx: &Ctx, primitive: usize, axis: usize, delta: f64) -> Result<Sample> {
        let sample = displaced(
            ctx,
            self.supercell,
            &self.to_fractional,
            &self.engine,
            [primitive, axis],
            delta,
        );
        self.evaluations.set(self.evaluations.get() + 1);
        sample
    }

    /// Largest component of the mean force of a displaced pair.
    fn residual_force(&self) -> f64 {
        let samples = self.samples.borrow();
        let mut worst = 0.0_f64;
        for pair in samples.chunks(2) {
            if let [Some(plus), Some(minus)] = pair {
                for (a, b) in plus.forces.iter().zip(&minus.forces) {
                    for axis in 0..3 {
                        worst = worst.max((0.5 * (a[axis] + b[axis])).abs());
                    }
                }
            }
        }
        worst
    }
}

/// One engine call: the home-cell atom `which[0]` moved by `delta` Bohr along
/// the Cartesian axis `which[1]`, with forces of the right length.
pub(super) fn displaced<F>(
    ctx: &Ctx,
    supercell: &Supercell,
    to_fractional: &Mat3,
    engine: &F,
    which: [usize; 2],
    delta: f64,
) -> Result<Sample>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    let [primitive, axis] = which;
    let mut fractional = supercell.fractional.clone();
    for (i, coordinate) in fractional[primitive].iter_mut().enumerate() {
        *coordinate += delta * to_fractional[axis][i];
    }
    let sample = engine(
        ctx,
        &Request {
            lattice: supercell.lattice,
            fractional: &fractional,
            atom: primitive,
            axis,
            displacement: delta,
        },
    )?;
    if sample.forces.len() != supercell.atoms() {
        return Err(QError::InvalidInput {
            field: "phonons.forces".into(),
            message: format!(
                "the engine returned forces on {} atoms for a supercell of {}",
                sample.forces.len(),
                supercell.atoms()
            ),
        });
    }
    Ok(sample)
}

/// `r_κ = Σ_b Φ(0κ; b)` for every primitive-cell atom.
fn row_sums(primitive: usize, atoms: usize, values: &[f64]) -> Vec<[[f64; 3]; 3]> {
    let mut sums = vec![[[0.0; 3]; 3]; primitive];
    for (home, sum) in sums.iter_mut().enumerate() {
        for other in 0..atoms {
            for alpha in 0..3 {
                for beta in 0..3 {
                    sum[alpha][beta] += values[9 * (home * atoms + other) + 3 * alpha + beta];
                }
            }
        }
    }
    sums
}

/// Replace the force constants by `P Φ P`; returns the largest change.
fn project_translations(supercell: &Supercell, values: &mut [f64]) -> f64 {
    let primitive = supercell.primitive_atoms;
    let atoms = supercell.atoms();
    let rows = row_sums(primitive, atoms, values);
    // The sum over every row of the supercell: each primitive row once per cell.
    let mut total = [[0.0; 3]; 3];
    for row in &rows {
        for alpha in 0..3 {
            for beta in 0..3 {
                total[alpha][beta] += supercell.cells() as f64 * row[alpha][beta];
            }
        }
    }
    let count = atoms as f64;
    let mut largest = 0.0_f64;
    for home in 0..primitive {
        for (other, image) in supercell.images.iter().enumerate() {
            let partner = &rows[image.primitive];
            for alpha in 0..3 {
                for beta in 0..3 {
                    // Written so that the pair and its transpose receive
                    // bitwise the same change: the two row terms are added
                    // before anything else, and the total enters symmetrised.
                    let change = (0.5 * (total[alpha][beta] + total[beta][alpha]))
                        / (count * count)
                        - (rows[home][alpha][beta] + partner[beta][alpha]) / count;
                    values[9 * (home * atoms + other) + 3 * alpha + beta] += change;
                    largest = largest.max(change.abs());
                }
            }
        }
    }
    largest
}

fn truncation(images: &Images, primitive: usize, atoms: usize, values: &[f64]) -> Truncation {
    let inscribed_radius = images.inscribed_radius();
    let mut largest = 0.0_f64;
    let mut boundary = None;
    for home in 0..primitive {
        for other in 0..atoms {
            let start = 9 * (home * atoms + other);
            let size = values[start..start + 9]
                .iter()
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            largest = largest.max(size);
            if images.distance(home, other) >= inscribed_radius - super::images::IMAGE_TOLERANCE {
                boundary = Some(boundary.map_or(size, |b: f64| b.max(size)));
            }
        }
    }
    Truncation {
        inscribed_radius,
        largest,
        boundary,
        threshold: BOUNDARY_THRESHOLD,
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "phonons::force_constants".into(),
        message: message.into(),
    }
}
