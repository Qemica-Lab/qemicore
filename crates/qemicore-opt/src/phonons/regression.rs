//! Force constants of any order fitted to forces from any displacement set.
//!
//! [`super::force_constants`] differences forces from one displaced atom at
//! a time, which fixes the second-order force constants and nothing above
//! them. This module instead takes *arbitrary* configurations — every atom
//! displaced at once, as random-displacement and molecular-dynamics data
//! are — and fits force constants of orders two to four to their forces by
//! least squares, inside the free space [`super::projector`] builds:
//!
//! ```text
//! F_{bβ} = − Σ_n Σ_{c ∋ b} (1/Π m_k!) Σ_{i: c_i = b} Σ_α δ_{α_i β} T_c[α] Π_{j≠i} u_{c_j α_j}
//! T_c    = M_c B_o x_o,     x = Z y
//! ```
//!
//! — the derivative of the Taylor expansion of the energy, cluster by
//! cluster — which is linear in the free parameters `y`. The normal
//! equations `Gᵀ G y = Gᵀ F` are accumulated configuration by configuration,
//! scaled to unit diagonal, and solved by eigendecomposition; the rank and
//! the condition number are reported, and a problem whose data do not
//! determine every free parameter is refused unless a ridge term is asked
//! for ([`Settings::ridge`]).
//!
//! # It reproduces the finite-displacement scheme
//!
//! With the systematic design ([`Design::Systematic`]: each home-cell atom
//! displaced by `±h` along each axis) and only the identity supplied, the fit
//! of the second order is the Frobenius-nearest force-constant matrix that is
//! translation invariant, index symmetric and on the sum rule to the central
//! differences — which is exactly what [`super::force_constants::compute`]
//! returns after its symmetrisation and its projection (both are orthogonal
//! projections that commute). The two agree to round-off, and the integration
//! test holds them to `1e-10` of the largest force constant on an anharmonic
//! model.
//!
//! # Random displacements and `±u` pairs
//!
//! [`Design::Random`] displaces every atom of the supercell by a fixed length
//! in a uniformly random direction, as phono3py's random-displacement mode
//! does; with `pairs` each configuration is followed by its negative, which
//! cancels the odd orders from a harmonic fit and the even orders from a
//! cubic one. The generator is the crate-wide `SplitMix64` of
//! `qemicore_sim::rng` with the Box–Muller transform, seeded, so a design is
//! reproducible from its settings.
//!
//! # What is reported
//!
//! [`Report`]: the counts of clusters, orbits, symmetry and free parameters
//! per order; the rank and condition of the scaled normal matrix; the force
//! residual, absolute and relative to the forces; the largest standard error
//! of a second-order force constant of an orbit representative, from the
//! residual variance and the inverse normal matrix (the usual
//! ordinary-least-squares estimate, which assumes uncorrelated residuals);
//! and the mean force over the configurations, which estimates the force at
//! the undisplaced structure when the design is symmetric.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;

use super::force_constants::{self, ForceConstants, Sample, check_masses};
use super::images::Images;
use super::lattice::{inverse, length, row_times};
use super::projector::{Projector, SupercellGroup, components, digits};
use super::supercell::Supercell;
use crate::cell::{Crystal, Operation};

/// Eigenvalue of the scaled normal matrix, relative to its largest, below
/// which a direction is not determined by the data.
pub const RANK_TOLERANCE: f64 = 1e-12;
/// Largest number of configurations in one fit.
pub const MAX_CONFIGURATIONS: usize = 100_000;
/// Largest number of free parameters over all orders.
pub const MAX_FREE_PARAMETERS: usize = 8_000;

/// One order of the force-constant expansion to fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Order {
    /// `1` to [`super::projector::MAX_ORDER`]. Order one is the force at the
    /// undisplaced structure, `Φ_α(a) = −F_α(a)`: fitting it keeps a
    /// structure that is not exactly relaxed from biasing the other orders
    /// when the design is not symmetric, and removes that force from the
    /// residual.
    pub order: usize,
    /// Largest nearest-image distance, Bohr, between any two atoms of a
    /// cluster; `None` keeps every cluster of the supercell.
    pub cutoff: Option<f64>,
}

/// What [`fit`] and [`run`] are asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Supercell matrix: rows are the supercell vectors in primitive ones.
    pub supercell: [[i32; 3]; 3],
    /// The orders fitted together, each at most once.
    pub orders: Vec<Order>,
    /// Whether the acoustic sum rule is part of the projection of every
    /// order. Off only for models whose atoms are tied to their sites.
    pub correct_acoustic_sum: bool,
    /// Ridge term added to the scaled normal matrix, dimensionless: a
    /// fraction of each free parameter's own curvature. Zero, the default,
    /// is plain least squares and refuses under-determined data.
    pub ridge: f64,
}

impl Settings {
    /// Second order only, no cutoff, the sum rule imposed, no ridge.
    #[must_use]
    pub fn harmonic(supercell: [[i32; 3]; 3]) -> Self {
        Self {
            supercell,
            orders: vec![Order {
                order: 2,
                cutoff: None,
            }],
            correct_acoustic_sum: true,
            ridge: 0.0,
        }
    }
}

/// How the configurations are displaced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Design {
    /// Each home-cell atom by `±step` Bohr along each Cartesian axis, in the
    /// order the finite-displacement scheme uses: atom, axis, `+` then `−`.
    Systematic {
        /// Displacement, Bohr.
        step: f64,
    },
    /// Every supercell atom by `amplitude` Bohr in a uniformly random
    /// direction.
    Random {
        /// Length of each atom's displacement, Bohr.
        amplitude: f64,
        /// Number of random configurations, before pairing.
        count: usize,
        /// Whether each configuration is followed by its negative.
        pairs: bool,
        /// Seed of the generator.
        seed: u64,
    },
}

/// One configuration with its forces.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    /// Cartesian displacement of every supercell atom from its site, Bohr,
    /// in the atom order of [`Supercell`].
    pub displacements: Vec<[f64; 3]>,
    /// Forces `−∂E/∂r` on every supercell atom, Hartree per Bohr, same order.
    pub forces: Vec<[f64; 3]>,
}

/// The geometry an engine is asked for forces at by [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Request<'a> {
    /// Supercell lattice vectors as rows, Bohr.
    pub lattice: [[f64; 3]; 3],
    /// Fractional positions in the supercell, in the atom order of
    /// [`Supercell`], not wrapped.
    pub fractional: &'a [[f64; 3]],
    /// Index of the configuration in the design.
    pub configuration: usize,
    /// The Cartesian displacements that produced `fractional`, Bohr.
    pub displacements: &'a [[f64; 3]],
}

/// Counts of one order's projection.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderReport {
    /// The order.
    pub order: usize,
    /// The cutoff used, Bohr.
    pub cutoff: Option<f64>,
    /// Clusters of the supercell represented.
    pub clusters: usize,
    /// Orbits with at least one parameter.
    pub orbits: usize,
    /// Parameters after the space group and exchange symmetry.
    pub symmetry_parameters: usize,
    /// Parameters after the sum rule as well.
    pub free_parameters: usize,
}

/// How well the fit describes its data.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Configurations fitted.
    pub configurations: usize,
    /// Force components fitted, `3 N_super` per configuration.
    pub equations: usize,
    /// Per-order counts.
    pub orders: Vec<OrderReport>,
    /// Free parameters over all orders.
    pub free_parameters: usize,
    /// Rank of the scaled normal matrix.
    pub rank: usize,
    /// Largest over smallest kept eigenvalue of the scaled normal matrix,
    /// ridge included.
    pub condition: f64,
    /// The ridge term used.
    pub ridge: f64,
    /// Root mean square of the force components fitted, Hartree per Bohr.
    pub force_rms: f64,
    /// Root mean square of the residual force components, Hartree per Bohr.
    pub residual_rms: f64,
    /// `‖F − G y‖ / ‖F‖`.
    pub relative_residual: f64,
    /// Largest residual force component, Hartree per Bohr.
    pub largest_residual: f64,
    /// Largest standard error of a second-order force constant of an orbit
    /// representative, Hartree per Bohr², from the residual variance; `None`
    /// when no second order was fitted or the data leave no degree of
    /// freedom for the variance.
    pub second_order_sigma: Option<f64>,
    /// Largest displacement of any atom in any configuration, Bohr.
    pub largest_displacement: f64,
    /// Largest component of the fitted force at the undisplaced structure,
    /// `−Φ_α(a)`, Hartree per Bohr, when order one was fitted.
    pub reference_force: Option<f64>,
    /// The force at the undisplaced structure, largest component, Hartree per
    /// Bohr: [`Report::reference_force`] when order one was fitted, otherwise
    /// the largest component of the mean force over the configurations,
    /// which estimates it for a symmetric design.
    pub residual_force: f64,
    /// Number of space-group operations supplied (one, the identity, when
    /// none was).
    pub operations: usize,
    /// Largest distance, Bohr, by which an operation misses an atom.
    pub symmetry_residual: f64,
}

/// Force constants of order three or four, home-cell anchored.
#[derive(Debug, Clone, PartialEq)]
pub struct HigherOrder {
    /// The order.
    pub order: usize,
    /// The supercell they were fitted in.
    pub supercell: Supercell,
    /// Fractional positions of the primitive cell.
    pub primitive_fractional: Vec<[f64; 3]>,
    /// Masses of the primitive-cell atoms, unified atomic mass units.
    pub masses: Vec<f64>,
    /// The cluster cutoff, Bohr.
    pub cutoff: Option<f64>,
    /// Largest `|Σ_{aₙ} Φ(a₁…aₙ)|` over the home-anchored tuples.
    pub acoustic_sum_residual: f64,
    entries: Vec<Entry>,
    images: Images,
}

/// One home-anchored force constant of order `n`.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// Supercell atoms, the first in the home cell; every ordering of a
    /// cluster with a home-cell atom first appears once.
    pub atoms: Vec<usize>,
    /// `3ⁿ` components, first index slowest, Hartree per Bohrⁿ.
    pub values: Vec<f64>,
}

impl HigherOrder {
    /// Atoms in the primitive cell.
    #[must_use]
    pub fn primitive_atoms(&self) -> usize {
        self.supercell.primitive_atoms
    }

    /// The home-anchored force constants.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The nearest-image lattice translations of a (home atom, supercell
    /// atom) pair, as [`ForceConstants::images`] gives them.
    ///
    /// # Panics
    /// When either index is out of range.
    #[must_use]
    pub fn images(&self, home: usize, other: usize) -> &[[i32; 3]] {
        assert!(home < self.primitive_atoms() && other < self.supercell.atoms());
        self.images.of(home, other)
    }

    /// The same force constants multiplied by `factor`.
    #[must_use]
    pub fn scaled(&self, factor: f64) -> Self {
        let mut out = self.clone();
        for entry in &mut out.entries {
            entry.values.iter_mut().for_each(|v| *v *= factor);
        }
        out.acoustic_sum_residual *= factor.abs();
        out
    }
}

/// The result of a fit.
#[derive(Debug, Clone, PartialEq)]
pub struct Regression {
    /// Second-order force constants, when order two was fitted.
    pub second: Option<ForceConstants>,
    /// Orders three and four, in ascending order.
    pub higher: Vec<HigherOrder>,
    /// How well the fit describes its data.
    pub report: Report,
}

/// Standard normal draws from [`qemicore_sim::rng::SplitMix64`] (Steele, Lea
/// and Flood 2014) by the Box–Muller transform, one cosine branch per pair of
/// uniforms.
#[derive(Debug, Clone)]
pub(super) struct NormalStream(qemicore_sim::rng::SplitMix64);

impl NormalStream {
    pub(super) fn new(seed: u64) -> Self {
        Self(qemicore_sim::rng::SplitMix64::new(seed))
    }

    /// Standard normal, by Box–Muller; `1 − U` keeps the logarithm finite.
    pub(super) fn normal(&mut self) -> f64 {
        let u = 1.0 - self.0.next_f64();
        let v = self.0.next_f64();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// The configurations of a design, Cartesian displacements in Bohr.
///
/// # Errors
/// [`QError::InvalidInput`] for a step or amplitude that is not finite and
/// positive, or a count of zero or above [`MAX_CONFIGURATIONS`].
pub fn displacements(supercell: &Supercell, design: &Design) -> Result<Vec<Vec<[f64; 3]>>> {
    let atoms = supercell.atoms();
    match *design {
        Design::Systematic { step } => {
            if !(step.is_finite() && step > 0.0) {
                return Err(invalid(format!(
                    "the displacement step must be finite and positive, got {step}"
                )));
            }
            let mut out = Vec::with_capacity(6 * supercell.primitive_atoms);
            for atom in 0..supercell.primitive_atoms {
                for axis in 0..3 {
                    for sign in [1.0, -1.0] {
                        let mut u = vec![[0.0; 3]; atoms];
                        u[atom][axis] = sign * step;
                        out.push(u);
                    }
                }
            }
            Ok(out)
        }
        Design::Random {
            amplitude,
            count,
            pairs,
            seed,
        } => {
            if !(amplitude.is_finite() && amplitude > 0.0) {
                return Err(invalid(format!(
                    "the random displacement amplitude must be finite and positive, got \
                     {amplitude}"
                )));
            }
            let total = count * (1 + usize::from(pairs));
            if count == 0 || total > MAX_CONFIGURATIONS {
                return Err(invalid(format!(
                    "expected 1 to {MAX_CONFIGURATIONS} configurations, got {total}"
                )));
            }
            let mut random = NormalStream::new(seed);
            let mut out = Vec::with_capacity(total);
            for _ in 0..count {
                let u: Vec<[f64; 3]> = (0..atoms)
                    .map(|_| {
                        loop {
                            let v = [random.normal(), random.normal(), random.normal()];
                            let norm = length(v);
                            if norm > 1e-12 {
                                break v.map(|x| amplitude * x / norm);
                            }
                        }
                    })
                    .collect();
                if pairs {
                    let negative = u.iter().map(|v| v.map(|x| -x)).collect();
                    out.push(u);
                    out.push(negative);
                } else {
                    out.push(u);
                }
            }
            Ok(out)
        }
    }
}

/// Fit force constants to forces an engine computes on a design.
///
/// `forces` is called once per configuration of [`displacements`], in
/// order, with the displaced supercell; its contract is that of
/// [`super::force_constants::compute`]'s engine. Then [`fit`].
///
/// # Errors
/// Those of [`displacements`] and [`fit`]; [`QError::InvalidInput`] for
/// forces of the wrong length; [`QError::Numeric`] for a non-finite energy or
/// force; [`QError::Cancelled`]; and whatever the engine returns.
pub fn run<F>(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    operations: &[Operation],
    design: &Design,
    forces: F,
) -> Result<Regression>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    ctx.check_cancelled()?;
    let supercell = Supercell::new(crystal, settings.supercell)?;
    let configurations = displacements(&supercell, design)?;
    let observations = evaluate(ctx, &supercell, &configurations, &forces)?;
    fit(ctx, crystal, masses, settings, operations, &observations)
}

/// Forces on each configuration, as observations.
pub(super) fn evaluate<F>(
    ctx: &Ctx,
    supercell: &Supercell,
    configurations: &[Vec<[f64; 3]>],
    forces: &F,
) -> Result<Vec<Observation>>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    let to_fractional = inverse(&supercell.lattice)
        .ok_or_else(|| internal("the supercell lattice of a validated crystal is singular"))?;
    let mut out = Vec::with_capacity(configurations.len());
    for (index, u) in configurations.iter().enumerate() {
        ctx.check_cancelled()?;
        let fractional: Vec<[f64; 3]> = supercell
            .fractional
            .iter()
            .zip(u)
            .map(|(s, d)| {
                let shift = row_times(*d, &to_fractional);
                [0, 1, 2].map(|i| s[i] + shift[i])
            })
            .collect();
        let sample = forces(
            ctx,
            &Request {
                lattice: supercell.lattice,
                fractional: &fractional,
                configuration: index,
                displacements: u,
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
        if !sample.energy.is_finite() || sample.forces.iter().flatten().any(|f| !f.is_finite()) {
            return Err(QError::Numeric {
                operation: "phonon regression".into(),
                message: "the engine returned a non-finite energy or force".into(),
            });
        }
        out.push(Observation {
            displacements: u.clone(),
            forces: sample.forces,
        });
        ctx.progress(
            Some(u64::try_from(index + 1).unwrap_or(u64::MAX)),
            None,
            Some((index + 1) as f64 / configurations.len() as f64),
        );
    }
    Ok(out)
}

/// The supercell, the image table and the projectors of every order.
pub(super) struct Space {
    pub(super) supercell: Supercell,
    pub(super) images: Images,
    pub(super) projectors: Vec<Projector>,
    pub(super) operations: usize,
    pub(super) symmetry_residual: f64,
}

impl Space {
    pub(super) fn new(
        ctx: &Ctx,
        crystal: &Crystal,
        settings: &Settings,
        operations: &[Operation],
    ) -> Result<Self> {
        let supercell = Supercell::new(crystal, settings.supercell)?;
        let mut orders: Vec<Order> = settings.orders.clone();
        orders.sort_by_key(|o| o.order);
        if orders.is_empty() || orders.windows(2).any(|w| w[0].order == w[1].order) {
            return Err(invalid(
                "list each order to fit once, at least one of them".into(),
            ));
        }
        let images = Images::new(&supercell)?;
        let group = SupercellGroup::new(crystal, &supercell, operations)?;
        let mut projectors = Vec::with_capacity(orders.len());
        for order in &orders {
            projectors.push(Projector::new(
                ctx,
                &supercell,
                &images,
                &group,
                order.order,
                order.cutoff,
                settings.correct_acoustic_sum,
            )?);
        }
        Ok(Self {
            supercell,
            images,
            projectors,
            operations: operations.len().max(1),
            symmetry_residual: group.residual,
        })
    }
}

/// Bytes [`fit`] reserves: the normal matrix in symmetry and in free
/// parameters, one configuration's design matrix, and the sum-rule null
/// space.
#[must_use]
pub fn workspace_bytes(supercell_atoms: usize, symmetry: usize, free: usize) -> u64 {
    let (n, m, k) = (supercell_atoms as u64, symmetry as u64, free as u64);
    8 * (m * m + 3 * k * k + 3 * n * m + m * k)
}

/// Fit force constants to observations.
///
/// The observations may come from [`displacements`], from molecular
/// dynamics, or from [`super::tdep::sample`]: any set of displaced supercells
/// with their forces, displacements measured from the sites of `crystal`.
///
/// # Errors
/// [`QError::InvalidInput`] for a crystal, masses, supercell or orders that
/// cannot be used, operations [`super::symmetric::plan`] refuses, no
/// observation or more than [`MAX_CONFIGURATIONS`], an observation of the
/// wrong length or with non-finite numbers, a negative or non-finite ridge,
/// more than [`MAX_FREE_PARAMETERS`] free parameters, and data that do not
/// determine every free parameter when no ridge is given;
/// [`QError::MemoryExceeded`]; [`QError::Cancelled`]; and whatever the
/// eigensolver returns.
#[allow(clippy::too_many_lines)] // Accumulate, solve, measure, assemble.
pub fn fit(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    operations: &[Operation],
    observations: &[Observation],
) -> Result<Regression> {
    ctx.check_cancelled()?;
    crystal.validate()?;
    check_masses(masses, crystal.fractional.len())?;
    if !(settings.ridge.is_finite() && settings.ridge >= 0.0) {
        return Err(invalid(format!(
            "the ridge term must be finite and non-negative, got {}",
            settings.ridge
        )));
    }
    if observations.is_empty() || observations.len() > MAX_CONFIGURATIONS {
        return Err(invalid(format!(
            "expected 1 to {MAX_CONFIGURATIONS} observations, got {}",
            observations.len()
        )));
    }
    let stage = ctx.stage("phonon_regression");
    let ctx = &*stage;
    let space = Space::new(ctx, crystal, settings, operations)?;
    let atoms = space.supercell.atoms();
    for observation in observations {
        if observation.displacements.len() != atoms || observation.forces.len() != atoms {
            return Err(invalid(format!(
                "every observation needs a displacement and a force for each of the {atoms} \
                 supercell atoms"
            )));
        }
        if observation
            .displacements
            .iter()
            .chain(&observation.forces)
            .flatten()
            .any(|x| !x.is_finite())
        {
            return Err(QError::Numeric {
                operation: "phonon regression".into(),
                message: "an observation holds a non-finite displacement or force".into(),
            });
        }
    }
    let symmetry: usize = space.projectors.iter().map(|p| p.symmetry_parameters).sum();
    let free: usize = space.projectors.iter().map(|p| p.free_parameters).sum();
    if free > MAX_FREE_PARAMETERS {
        return Err(invalid(format!(
            "{free} free parameters exceed {MAX_FREE_PARAMETERS}; supply the space group or use \
             cutoffs"
        )));
    }
    let _workspace = Reservation::new(ctx, workspace_bytes(atoms, symmetry, free))?;
    let mut x_offsets = Vec::with_capacity(space.projectors.len());
    let mut y_offsets = Vec::with_capacity(space.projectors.len());
    let (mut xo, mut yo) = (0, 0);
    for p in &space.projectors {
        x_offsets.push(xo);
        y_offsets.push(yo);
        xo += p.symmetry_parameters;
        yo += p.free_parameters;
    }

    // Normal equations in the symmetry parameters.
    let mut normal_x = vec![0.0; symmetry * symmetry];
    let mut rhs_x = vec![0.0; symmetry];
    let mut force_squares = 0.0;
    let mut mean_force = vec![[0.0; 3]; atoms];
    let mut largest_displacement = 0.0_f64;
    for (done, observation) in observations.iter().enumerate() {
        ctx.check_cancelled()?;
        let rows = design_rows(&space, &x_offsets, &observation.displacements);
        for (row, entries) in rows.iter().enumerate() {
            let force = observation.forces[row / 3][row % 3];
            force_squares += force * force;
            for &(i, gi) in entries {
                rhs_x[i] += gi * force;
                for &(j, gj) in entries {
                    normal_x[i * symmetry + j] += gi * gj;
                }
            }
        }
        for (mean, f) in mean_force.iter_mut().zip(&observation.forces) {
            for axis in 0..3 {
                mean[axis] += f[axis];
            }
        }
        for u in &observation.displacements {
            largest_displacement = largest_displacement.max(length(*u));
        }
        if done % 16 == 15 {
            ctx.progress(
                None,
                None,
                Some((done + 1) as f64 / observations.len() as f64),
            );
        }
    }

    // To the free parameters: N_y = Zᵀ N_x Z, b_y = Zᵀ b_x, block by block.
    let z = block_null(&space.projectors, symmetry, free, &x_offsets, &y_offsets);
    let normal_y = congruence(&normal_x, &z, symmetry, free);
    let rhs_y: Vec<f64> = (0..free)
        .map(|j| (0..symmetry).map(|i| z[i * free + j] * rhs_x[i]).sum())
        .collect();
    let solved = solve(ctx, &normal_y, &rhs_y, free, settings.ridge)?;
    if solved.rank < free && settings.ridge == 0.0 {
        let counts: Vec<String> = space
            .projectors
            .iter()
            .map(|p| format!("order {}: {}", p.order, p.free_parameters))
            .collect();
        return Err(invalid(format!(
            "the {} observations determine {} of the {free} free parameters ({}); add \
             configurations, displace more atoms, supply the space group, shorten the cutoffs, \
             or give a ridge term",
            observations.len(),
            solved.rank,
            counts.join(", ")
        )));
    }
    let x: Vec<f64> = (0..symmetry)
        .map(|i| (0..free).map(|j| z[i * free + j] * solved.y[j]).sum())
        .collect();

    // Residuals, from the fitted force constants themselves.
    let mut residual_squares = 0.0;
    let mut largest_residual = 0.0_f64;
    for observation in observations {
        ctx.check_cancelled()?;
        let rows = design_rows(&space, &x_offsets, &observation.displacements);
        for (row, entries) in rows.iter().enumerate() {
            let predicted: f64 = entries.iter().map(|&(i, g)| g * x[i]).sum();
            let r = observation.forces[row / 3][row % 3] - predicted;
            residual_squares += r * r;
            largest_residual = largest_residual.max(r.abs());
        }
    }
    let equations = 3 * atoms * observations.len();
    let second_order_sigma = sigma(
        &space,
        &z,
        free,
        &x_offsets,
        &solved,
        residual_squares,
        equations,
    );

    // The sum rule's diagnostics: the same data fitted without it.
    let unconstrained = if settings.correct_acoustic_sum && symmetry > 0 {
        let free_all = solve(ctx, &normal_x, &rhs_x, symmetry, settings.ridge)?;
        Some(free_all.y)
    } else {
        None
    };

    let mut fitted_second = None;
    let mut higher = Vec::new();
    let mut reference_force = None;
    let primitive = space.supercell.primitive_atoms;
    for (p, offset) in space.projectors.iter().zip(&x_offsets) {
        let xs = &x[*offset..*offset + p.symmetry_parameters];
        if p.order == 1 {
            let largest = (0..atoms)
                .flat_map(|a| p.ordered(&[a], xs))
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            reference_force = Some(largest);
        } else if p.order == 2 {
            let values = second_order_values(p, xs, primitive, atoms);
            let (defect, correction) = match &unconstrained {
                Some(free_x) => {
                    let raw = second_order_values(
                        p,
                        &free_x[*offset..*offset + p.symmetry_parameters],
                        primitive,
                        atoms,
                    );
                    let defect = row_sum_defect(&raw, primitive, atoms);
                    let correction = raw
                        .iter()
                        .zip(&values)
                        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                    (defect, correction)
                }
                None => (row_sum_defect(&values, primitive, atoms), 0.0),
            };
            fitted_second = Some((defect, correction, values));
        } else {
            higher.push(higher_order(&space, p, xs, crystal, masses));
        }
    }
    let count = observations.len() as f64;
    let residual_force = reference_force.unwrap_or_else(|| {
        mean_force
            .iter()
            .flatten()
            .fold(0.0_f64, |m, f| m.max((f / count).abs()))
    });
    let second = fitted_second.map(|(defect, correction, values)| {
        force_constants::assemble(
            force_constants::Fitted {
                supercell: space.supercell.clone(),
                images: space.images.clone(),
                values,
                step: largest_displacement,
                acoustic_sum_defect: defect,
                acoustic_sum_corrected: settings.correct_acoustic_sum,
                acoustic_sum_correction: correction,
                residual_force,
                evaluations: observations.len(),
            },
            crystal,
            masses,
        )
    });
    let force_norm = force_squares.sqrt();
    let report = Report {
        configurations: observations.len(),
        equations,
        orders: space
            .projectors
            .iter()
            .map(|p| OrderReport {
                order: p.order,
                cutoff: p.cutoff,
                clusters: p.clusters_count,
                orbits: p.orbits_count,
                symmetry_parameters: p.symmetry_parameters,
                free_parameters: p.free_parameters,
            })
            .collect(),
        free_parameters: free,
        rank: solved.rank,
        condition: solved.condition,
        ridge: settings.ridge,
        force_rms: (force_squares / equations as f64).sqrt(),
        residual_rms: (residual_squares / equations as f64).sqrt(),
        relative_residual: if force_norm > 0.0 {
            residual_squares.sqrt() / force_norm
        } else {
            0.0
        },
        largest_residual,
        second_order_sigma,
        largest_displacement,
        reference_force,
        residual_force,
        operations: space.operations,
        symmetry_residual: space.symmetry_residual,
    };
    Ok(Regression {
        second,
        higher,
        report,
    })
}

/// The rows of the design matrix of one configuration, sparse over the
/// concatenated symmetry parameters: row `3b + β` is `∂F_{bβ}/∂x`.
pub(super) fn design_rows(
    space: &Space,
    x_offsets: &[usize],
    u: &[[f64; 3]],
) -> Vec<Vec<(usize, f64)>> {
    let atoms = space.supercell.atoms();
    // Rows are sparse, so they are accumulated in maps keyed by column.
    let mut rows: Vec<std::collections::BTreeMap<usize, f64>> =
        vec![std::collections::BTreeMap::new(); 3 * atoms];
    for (p, base) in space.projectors.iter().zip(x_offsets) {
        let n = p.order;
        let size = components(n);
        for cluster in &p.clusters {
            let orbit = &p.orbits[cluster.orbit];
            let m = orbit.parameters;
            if m == 0 {
                continue;
            }
            for i in 0..n {
                let b = cluster.atoms[i];
                for flat in 0..size {
                    let alpha = digits(n, flat);
                    let mut w = 1.0;
                    for j in 0..n {
                        if j != i {
                            w *= u[cluster.atoms[j]][alpha[j]];
                            if w == 0.0 {
                                break;
                            }
                        }
                    }
                    if w == 0.0 {
                        continue;
                    }
                    let row = &mut rows[3 * b + alpha[i]];
                    let scale = -cluster.weight * w;
                    for k in 0..m {
                        let value = cluster.map[flat * m + k];
                        if value != 0.0 {
                            *row.entry(base + orbit.offset + k).or_insert(0.0) += scale * value;
                        }
                    }
                }
            }
        }
    }
    rows.into_iter()
        .map(|row| row.into_iter().filter(|(_, v)| *v != 0.0).collect())
        .collect()
}

/// `Z` of all orders, block diagonal, row-major `symmetry × free`.
fn block_null(
    projectors: &[Projector],
    symmetry: usize,
    free: usize,
    x_offsets: &[usize],
    y_offsets: &[usize],
) -> Vec<f64> {
    let mut z = vec![0.0; symmetry * free];
    for ((p, xo), yo) in projectors.iter().zip(x_offsets).zip(y_offsets) {
        let (m, k) = (p.symmetry_parameters, p.free_parameters);
        for i in 0..m {
            for j in 0..k {
                z[(xo + i) * free + yo + j] = p.null[i * k + j];
            }
        }
    }
    z
}

/// `Zᵀ N Z` for `N` of size `m × m` and `Z` of `m × k`.
fn congruence(normal: &[f64], z: &[f64], m: usize, k: usize) -> Vec<f64> {
    let mut nz = vec![0.0; m * k];
    for i in 0..m {
        for l in 0..m {
            let a = normal[i * m + l];
            if a == 0.0 {
                continue;
            }
            for j in 0..k {
                nz[i * k + j] += a * z[l * k + j];
            }
        }
    }
    let mut out = vec![0.0; k * k];
    for l in 0..m {
        for i in 0..k {
            let a = z[l * k + i];
            if a == 0.0 {
                continue;
            }
            for j in 0..k {
                out[i * k + j] += a * nz[l * k + j];
            }
        }
    }
    out
}

/// A solved normal system: the solution, the scaling and eigenpairs that
/// produced it.
pub(super) struct Solved {
    pub(super) y: Vec<f64>,
    pub(super) rank: usize,
    pub(super) condition: f64,
    /// Jacobi scaling `s_i = N_ii^{-1/2}`, zero for an unobserved parameter.
    scale: Vec<f64>,
    /// Kept eigenvalues and eigenvectors of the scaled matrix.
    values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

/// Solve `N y = b` by eigendecomposition of the Jacobi-scaled matrix, the
/// ridge added to its diagonal; directions below [`RANK_TOLERANCE`] are
/// dropped (minimum norm).
pub(super) fn solve(
    ctx: &Ctx,
    normal: &[f64],
    rhs: &[f64],
    k: usize,
    ridge: f64,
) -> Result<Solved> {
    if k == 0 {
        return Ok(Solved {
            y: Vec::new(),
            rank: 0,
            condition: 1.0,
            scale: Vec::new(),
            values: Vec::new(),
            vectors: Vec::new(),
        });
    }
    let scale: Vec<f64> = (0..k)
        .map(|i| {
            let d = normal[i * k + i];
            if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }
        })
        .collect();
    let mut scaled = Matrix::<f64>::zeros(k, k);
    for i in 0..k {
        for j in 0..k {
            let mut value = 0.5 * (normal[i * k + j] + normal[j * k + i]) * scale[i] * scale[j];
            if i == j && scale[i] > 0.0 {
                value += ridge;
            }
            scaled.set(i, j, value);
        }
    }
    let (values, vectors) = eigh(ctx, &scaled)?;
    let largest = values.last().copied().unwrap_or(0.0);
    let threshold = RANK_TOLERANCE * largest.max(f64::MIN_POSITIVE);
    let kept: Vec<usize> = (0..k).filter(|&e| values[e] > threshold).collect();
    let smallest = kept.first().map_or(largest, |&e| values[e]);
    let rhs_scaled: Vec<f64> = (0..k).map(|i| rhs[i] * scale[i]).collect();
    let mut y = vec![0.0; k];
    let mut kept_values = Vec::with_capacity(kept.len());
    let mut kept_vectors = Vec::with_capacity(kept.len());
    for &e in &kept {
        let v: Vec<f64> = (0..k).map(|i| vectors.get(i, e)).collect();
        let projection: f64 = v.iter().zip(&rhs_scaled).map(|(a, b)| a * b).sum();
        for i in 0..k {
            y[i] += v[i] * projection / values[e];
        }
        kept_values.push(values[e]);
        kept_vectors.push(v);
    }
    for i in 0..k {
        y[i] *= scale[i];
    }
    Ok(Solved {
        y,
        rank: kept.len(),
        condition: if smallest > 0.0 {
            largest / smallest
        } else {
            f64::INFINITY
        },
        scale,
        values: kept_values,
        vectors: kept_vectors,
    })
}

/// Largest standard error of a second-order force constant of an orbit
/// representative.
fn sigma(
    space: &Space,
    z: &[f64],
    free: usize,
    x_offsets: &[usize],
    solved: &Solved,
    residual_squares: f64,
    equations: usize,
) -> Option<f64> {
    let (p, base) = space
        .projectors
        .iter()
        .zip(x_offsets)
        .find(|(p, _)| p.order == 2)?;
    if equations <= solved.rank {
        return None;
    }
    let variance = residual_squares / (equations - solved.rank) as f64;
    let mut largest = 0.0_f64;
    for orbit in &p.orbits {
        let m = orbit.parameters;
        if m == 0 {
            continue;
        }
        let cluster = &p.clusters[orbit.representative];
        for flat in 0..9 {
            // The functional in y, scaled: c_j s_j with c = map Z.
            let c: Vec<f64> = (0..free)
                .map(|j| {
                    let raw: f64 = (0..m)
                        .map(|k| {
                            cluster.map[flat * m + k] * z[(base + orbit.offset + k) * free + j]
                        })
                        .sum();
                    raw * solved.scale[j]
                })
                .collect();
            let var: f64 = solved
                .values
                .iter()
                .zip(&solved.vectors)
                .map(|(lambda, v)| {
                    let d: f64 = v.iter().zip(&c).map(|(a, b)| a * b).sum();
                    d * d / lambda
                })
                .sum();
            largest = largest.max((variance * var).sqrt());
        }
    }
    Some(largest)
}

/// `[home][atom][α][β]` from the second-order symmetry parameters.
pub(super) fn second_order_values(
    p: &Projector,
    x: &[f64],
    primitive: usize,
    atoms: usize,
) -> Vec<f64> {
    let mut values = vec![0.0; 9 * primitive * atoms];
    for home in 0..primitive {
        for other in 0..atoms {
            let block = p.ordered(&[home, other], x);
            values[9 * (home * atoms + other)..9 * (home * atoms + other + 1)]
                .copy_from_slice(&block);
        }
    }
    values
}

/// Largest `|Σ_b Φ_αβ(0κ; b)|`.
pub(super) fn row_sum_defect(values: &[f64], primitive: usize, atoms: usize) -> f64 {
    let mut largest = 0.0_f64;
    for home in 0..primitive {
        for ab in 0..9 {
            let sum: f64 = (0..atoms)
                .map(|b| values[9 * (home * atoms + b) + ab])
                .sum();
            largest = largest.max(sum.abs());
        }
    }
    largest
}

/// Every distinct ordering of a multiset.
fn distinct_orderings(items: &[usize]) -> Vec<Vec<usize>> {
    if items.is_empty() {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for (i, &first) in items.iter().enumerate() {
        if i > 0 && items[i] == items[i - 1] {
            continue;
        }
        let mut rest = items.to_vec();
        rest.remove(i);
        for mut tail in distinct_orderings(&rest) {
            tail.insert(0, first);
            out.push(tail);
        }
    }
    out
}

/// The home-anchored entries of an order above two.
fn higher_order(
    space: &Space,
    p: &Projector,
    x: &[f64],
    crystal: &Crystal,
    masses: &[f64],
) -> HigherOrder {
    let primitive = space.supercell.primitive_atoms;
    let size = components(p.order);
    let mut entries = Vec::new();
    for cluster in &p.clusters {
        for (i, &home) in cluster.atoms.iter().enumerate() {
            if home >= primitive || (i > 0 && cluster.atoms[i - 1] == home) {
                continue;
            }
            let mut rest = cluster.atoms.clone();
            rest.remove(i);
            for tail in distinct_orderings(&rest) {
                let mut atoms = vec![home];
                atoms.extend(tail);
                let values = p.ordered(&atoms, x);
                if values.iter().any(|v| *v != 0.0) {
                    entries.push(Entry { atoms, values });
                }
            }
        }
    }
    // The sum rule over the last atom, for every home-anchored prefix.
    let mut sums: std::collections::HashMap<Vec<usize>, Vec<f64>> =
        std::collections::HashMap::new();
    for entry in &entries {
        let prefix = entry.atoms[..p.order - 1].to_vec();
        let sum = sums.entry(prefix).or_insert_with(|| vec![0.0; size]);
        for (s, v) in sum.iter_mut().zip(&entry.values) {
            *s += v;
        }
    }
    let acoustic_sum_residual = sums.values().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    HigherOrder {
        order: p.order,
        supercell: space.supercell.clone(),
        primitive_fractional: crystal.fractional.clone(),
        masses: masses.to_vec(),
        cutoff: p.cutoff,
        acoustic_sum_residual,
        entries,
        images: space.images.clone(),
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "phonons.regression".into(),
        message,
    }
}

fn internal(message: &str) -> QError {
    QError::Internal {
        location: "phonons::regression".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orderings_of_a_multiset_are_distinct() {
        assert_eq!(distinct_orderings(&[1, 1, 2]).len(), 3);
        assert_eq!(distinct_orderings(&[1, 2, 3]).len(), 6);
        assert_eq!(distinct_orderings(&[4, 4]).len(), 1);
    }

    #[test]
    fn the_generator_is_reproducible_and_roughly_normal() {
        let mut a = NormalStream::new(7);
        let mut b = NormalStream::new(7);
        let draws: Vec<f64> = (0..20_000).map(|_| a.normal()).collect();
        assert_eq!(
            draws[..5],
            (0..5).map(|_| b.normal()).collect::<Vec<_>>()[..]
        );
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let var = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!(mean.abs() < 0.03, "{mean}");
        assert!((var - 1.0).abs() < 0.05, "{var}");
    }
}
