//! What a cell relaxation may hold, and how it is held.
//!
//! # Two kinds of constraint
//!
//! Most of what can be held is **linear** in the coordinates of
//! [`super::Chart`]: an atom, a fractional coordinate, a Cartesian strain
//! component, the shape of the cell, the crystal's symmetry, and the rigid
//! translation nothing constrains. Their intersection is one subspace, found
//! once, and the gradient and every step are projected onto it.
//!
//! The volume, a ratio of lattice-vector lengths and an angle between lattice
//! vectors are **curved** functions of a linear strain. They are held the way
//! [`crate::constraints`] holds a bond: the function's gradient joins the
//! projected-out directions at every geometry, and after every step the
//! strain is pulled back onto the surface by Newton corrections inside the
//! linear subspace, to [`RESTORE_TOLERANCE`]. The step the Hessian update
//! learns from is the one actually taken.
//!
//! # Symmetry is supplied, not found
//!
//! This crate cannot depend on the symmetry code, so operations arrive as
//! plain matrices acting on fractional coordinates. Each is checked against
//! the starting structure, and the set must be closed: the average over a set
//! that is not a group is not a projector, and is refused.
//!
//! # Symmetry is checked at every structure, never restored
//!
//! The group average keeps every step in the symmetric subspace, so in exact
//! arithmetic the structure keeps the group: for an operation `s → W s + w`
//! carrying atom `a` onto atom `b`, a symmetric displacement has
//! `W δ_a = δ_b`, and the miss `W s_a + w − s_b` does not change. What the
//! walk checks before every evaluation is that change, in Bohr in the
//! current cell, together with the change of the lattice's defect
//! `Wᵀ G W − G` (`G` the metric) as a length. Beyond [`SYMMETRY_TOLERANCE`]
//! the walk stops with an error naming the operation and the atom: a
//! structure that broke its symmetry numerically is not symmetrised back and
//! reported as if nothing had happened.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;

use super::chart::{
    Chart, Configuration, IDENTITY, Mat3, apply, det, dot, from_six, inverse, length, product,
    to_six, transpose,
};
use super::{Crystal, MAX_OPERATIONS, Settings, invalid, numeric};

/// Largest residual of a held volume, ratio or angle after a step: of
/// `ln(Ω/Ω₀)`, of the logarithm of a length ratio, or of a cosine.
pub const RESTORE_TOLERANCE: f64 = 1e-14;
/// Newton corrections allowed before a step is given up.
const RESTORE_ITERATIONS: usize = 30;
/// Tolerance on a symmetry operation: on the integrality of its matrix, on
/// the orthogonality of its Cartesian form, and in Bohr on where it puts an
/// atom.
pub const SYMMETRY_TOLERANCE: f64 = 1e-6;
/// Largest entry of `P² − P` for the symmetrising average to be a projector.
const CLOSURE_TOLERANCE: f64 = 1e-8;
/// Eigenvalue of the held-direction sum below which a direction is free.
const FREE: f64 = 1e-9;
/// Relative norm below which a held function's row is dependent on the rest.
const DEPENDENT: f64 = 1e-8;

/// A symmetry operation on fractional coordinates: `s → W s + w`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Operation {
    /// `W`, in the basis of the starting lattice vectors; integer-valued.
    pub rotation: [[f64; 3]; 3],
    /// `w`, in fractions of the lattice vectors.
    pub translation: [f64; 3],
}

/// Fractional coordinates of one atom held at their starting values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedFractional {
    /// The atom, zero-based.
    pub atom: usize,
    /// Which of its three fractional coordinates are held.
    pub axes: [bool; 3],
}

/// What is held during a relaxation. The default holds nothing.
///
/// Every target is the value at the starting structure.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Constraints {
    /// Hold the cell volume.
    pub fixed_volume: bool,
    /// Hold the cell shape: only a uniform scaling of the starting cell.
    pub fixed_shape: bool,
    /// Hold Cartesian components of the strain of the starting cell, in the
    /// order `xx, yy, zz, yz, xz, xy`. All six hold the cell.
    pub strain_mask: [bool; 6],
    /// Hold ratios of lattice-vector lengths: `[2, 0]` is `c/a`.
    pub fixed_ratios: Vec<[usize; 2]>,
    /// Hold the angles `α` (between `b` and `c`), `β` (`a`, `c`), `γ` (`a`, `b`).
    pub fixed_angles: [bool; 3],
    /// Hold these atoms at their fractional positions.
    pub fixed_atoms: Vec<usize>,
    /// Hold single fractional coordinates.
    pub fixed_fractional: Vec<FixedFractional>,
    /// Keep the structure invariant under these operations, which must form
    /// a group the starting structure has.
    pub symmetry: Vec<Operation>,
}

impl Constraints {
    /// Atoms only: the whole strain held.
    #[must_use]
    pub fn fixed_cell() -> Self {
        Self {
            strain_mask: [true; 6],
            ..Self::default()
        }
    }

    fn cell_held(&self) -> bool {
        self.strain_mask.iter().all(|held| *held)
    }

    /// Reject a set that contradicts itself, naming the members.
    fn check(&self, atoms: usize, pressure: f64) -> Result<()> {
        let refuse = |message: &str| Err(invalid("cell.constraints", message.into()));
        let curved = self.fixed_volume
            || !self.fixed_ratios.is_empty()
            || self.fixed_angles.iter().any(|held| *held);
        if self.fixed_volume && self.fixed_shape {
            return refuse(
                "fixed_volume with fixed_shape leaves the cell nothing to do; hold the whole \
                 strain with strain_mask instead",
            );
        }
        if self.fixed_shape && (curved || self.strain_mask.iter().any(|held| *held)) {
            return refuse(
                "fixed_shape already holds every ratio, angle and strain difference; it cannot \
                 be combined with fixed_ratios, fixed_angles or strain_mask",
            );
        }
        if self.cell_held() && curved {
            return refuse(
                "strain_mask holds the whole cell; fixed_volume, fixed_ratios and fixed_angles \
                 have nothing left to hold",
            );
        }
        if pressure != 0.0 && (self.fixed_volume || self.cell_held()) {
            return refuse(
                "an external pressure with the volume held: the pΩ term is constant and the \
                 pressure would be ignored",
            );
        }
        for (k, [i, j]) in self.fixed_ratios.iter().enumerate() {
            if *i > 2 || *j > 2 || i == j {
                return refuse("fixed_ratios names two different lattice vectors, each 0, 1 or 2");
            }
            let repeated = self.fixed_ratios[..k]
                .iter()
                .any(|[a, b]| (a == i && b == j) || (a == j && b == i));
            if repeated {
                return refuse("fixed_ratios holds the same ratio twice");
            }
        }
        if self.fixed_ratios.len() > 2 {
            return refuse(
                "fixed_ratios holds three ratios of three lengths; two of them determine the third",
            );
        }
        let mut seen = vec![[false; 3]; atoms];
        let whole = self.fixed_atoms.iter().map(|atom| (*atom, [true; 3]));
        let single = self.fixed_fractional.iter().map(|f| (f.atom, f.axes));
        for (atom, axes) in whole.chain(single) {
            if atom >= atoms {
                return Err(invalid(
                    "cell.constraints",
                    format!("atom {atom} is held and the cell has {atoms} atoms"),
                ));
            }
            for axis in 0..3 {
                if axes[axis] && seen[atom][axis] {
                    return Err(invalid(
                        "cell.constraints",
                        format!("fractional coordinate {axis} of atom {atom} is held twice"),
                    ));
                }
                seen[atom][axis] |= axes[axis];
            }
        }
        if self.symmetry.len() > MAX_OPERATIONS {
            return Err(invalid(
                "cell.constraints",
                format!(
                    "{} symmetry operations exceed the ceiling of {MAX_OPERATIONS}",
                    self.symmetry.len()
                ),
            ));
        }
        Ok(())
    }
}

/// What was held, and how well.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintReport {
    /// The constraints in force, by name. `translation` is the rigid shift
    /// removed along every lattice vector no held coordinate pins.
    pub held: Vec<String>,
    /// Coordinates left free, of the `3N + 6`.
    pub free_dimension: usize,
    /// Of those, the free atomic coordinates: the internal parameters left by
    /// the symmetry, the held atoms and the removed rigid translation.
    pub free_internal: usize,
    /// Of those, the free strain components: the strains invariant under the
    /// point group less what the strain mask, the shape, the volume, ratios
    /// and angles hold. `free_internal + free_strain = free_dimension`.
    pub free_strain: usize,
    /// Symmetry operations applied.
    pub symmetry_operations: usize,
    /// Largest distance, in Bohr, by which a symmetry operation missed an
    /// atom of the starting structure. The start is not symmetrised, so this
    /// much asymmetry is kept.
    pub symmetry_residual: f64,
    /// Largest change of that miss, or of the lattice's defect under an
    /// operation expressed as a length, over every structure the closure was
    /// asked to evaluate, in Bohr. Zero without symmetry operations; never
    /// above [`SYMMETRY_TOLERANCE`], since the walk stops there.
    pub symmetry_drift: f64,
    /// Largest `|Ω/Ω₀ − 1|` over the history when the volume is held.
    pub volume_drift: Option<f64>,
    /// Largest residual of a held volume, ratio or angle at the final
    /// structure, in the units of [`RESTORE_TOLERANCE`].
    pub max_violation: f64,
    /// Largest force component the constraints hold against, Hartree per Bohr.
    pub held_force: f64,
    /// Largest stress component the constraints hold against, Hartree per Bohr³.
    pub held_stress: f64,
}

/// A curved function of the strain held at its starting value.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    /// `ln det F`.
    Volume,
    /// `ln|F a_i| − ln|F a_j|`.
    Ratio(usize, usize),
    /// The cosine of the angle between `F a_i` and `F a_j`.
    Angle(usize, usize),
}

impl Held {
    fn name(self) -> String {
        match self {
            Self::Volume => "fixed_volume".into(),
            Self::Ratio(i, j) => format!("fixed_ratio[{i},{j}]"),
            Self::Angle(i, j) => format!("fixed_angle[{i},{j}]"),
        }
    }

    fn value(self, reference: &Mat3, f: &Mat3) -> f64 {
        match self {
            Self::Volume => det(f).ln(),
            Self::Ratio(i, j) => {
                length(apply(f, reference[i])).ln() - length(apply(f, reference[j])).ln()
            }
            Self::Angle(i, j) => {
                let (vi, vj) = (apply(f, reference[i]), apply(f, reference[j]));
                dot(vi, vj) / (length(vi) * length(vj))
            }
        }
    }

    /// The derivative of [`Held::value`] with respect to the six strain
    /// components. `None` for a singular deformation.
    fn row(self, reference: &Mat3, f: &Mat3) -> Option<[f64; 6]> {
        let outer = |v: [f64; 3], a: [f64; 3], scale: f64| -> Mat3 {
            [0, 1, 2].map(|i| [0, 1, 2].map(|j| scale * v[i] * a[j]))
        };
        let add =
            |x: Mat3, y: Mat3| -> Mat3 { [0, 1, 2].map(|i| [0, 1, 2].map(|j| x[i][j] + y[i][j])) };
        let derivative = match self {
            Self::Volume => inverse(f)?,
            Self::Ratio(i, j) => {
                let (vi, vj) = (apply(f, reference[i]), apply(f, reference[j]));
                add(
                    outer(vi, reference[i], 1.0 / dot(vi, vi)),
                    outer(vj, reference[j], -1.0 / dot(vj, vj)),
                )
            }
            Self::Angle(i, j) => {
                let (ai, aj) = (reference[i], reference[j]);
                let (vi, vj) = (apply(f, ai), apply(f, aj));
                let (ni, nj) = (length(vi), length(vj));
                let cosine = dot(vi, vj) / (ni * nj);
                let cross = add(
                    outer(vj, ai, 1.0 / (ni * nj)),
                    outer(vi, aj, 1.0 / (ni * nj)),
                );
                let own = add(
                    outer(vi, ai, -cosine / (ni * ni)),
                    outer(vj, aj, -cosine / (nj * nj)),
                );
                add(cross, own)
            }
        };
        Some(to_six(&derivative))
    }
}

/// The supplied group as the walk checks it at every structure.
#[derive(Debug)]
struct Watch {
    operations: Vec<Operation>,
    /// For each operation, the atom each atom is carried onto.
    images: Vec<Vec<usize>>,
    /// Fractional positions of the start.
    start: Vec<[f64; 3]>,
    /// `Wᵀ G₀ W − G₀` of each operation at the start.
    defects: Vec<Mat3>,
}

/// Where the symmetry moved most at one structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Drift {
    /// Bohr.
    pub(super) size: f64,
    /// Index of the operation.
    pub(super) operation: usize,
    /// The atom whose miss changed most; `None` when the lattice did.
    pub(super) atom: Option<usize>,
}

impl Watch {
    /// `Wᵀ G W − G` for lattice rows `A`, `G = A Aᵀ`.
    fn defect(operation: &Operation, lattice: &Mat3) -> Mat3 {
        let metric = product(lattice, &transpose(lattice));
        let w = &operation.rotation;
        let moved = product(&product(&transpose(w), &metric), w);
        [0, 1, 2].map(|i| [0, 1, 2].map(|j| moved[i][j] - metric[i][j]))
    }

    fn drift(&self, configuration: &Configuration) -> Drift {
        let lattice = &configuration.lattice;
        let to_cartesian = transpose(lattice);
        let longest = lattice.iter().fold(0.0_f64, |m, v| m.max(length(*v)));
        let mut worst = Drift {
            size: 0.0,
            operation: 0,
            atom: None,
        };
        for (index, (operation, images)) in self.operations.iter().zip(&self.images).enumerate() {
            // A metric change dG of a vector of length L moves its image by
            // about dG / (2L).
            let defect = Self::defect(operation, lattice);
            let change = super::max_difference(&defect, &self.defects[index]) / (2.0 * longest);
            if change > worst.size {
                worst = Drift {
                    size: change,
                    operation: index,
                    atom: None,
                };
            }
            for (a, &b) in images.iter().enumerate() {
                let delta = |atom: usize| {
                    [0, 1, 2].map(|k| configuration.fractional[atom][k] - self.start[atom][k])
                };
                let moved = apply(&operation.rotation, delta(a));
                let target = delta(b);
                let miss = [0, 1, 2].map(|k| moved[k] - target[k]);
                let size = length(apply(&to_cartesian, miss));
                if size > worst.size {
                    worst = Drift {
                        size,
                        operation: index,
                        atom: Some(a),
                    };
                }
            }
        }
        worst
    }
}

/// The subspace a relaxation moves in.
#[derive(Debug)]
pub(super) struct Subspace {
    /// Projector onto the intersection of the linear constraints.
    linear: Matrix<f64>,
    /// Dimension of that intersection.
    linear_rank: usize,
    /// Dimension of its atomic block.
    atomic_rank: usize,
    held: Vec<(Held, f64)>,
    names: Vec<String>,
    operations: usize,
    symmetry_residual: f64,
    watch: Option<Watch>,
    pub(super) volume_held: bool,
}

impl Subspace {
    pub(super) fn new(
        ctx: &Ctx,
        chart: &Chart,
        crystal: &Crystal,
        settings: &Settings,
    ) -> Result<Self> {
        let constraints = &settings.constraints;
        let atoms = chart.atoms();
        constraints.check(atoms, settings.pressure)?;
        let n = chart.dimension();
        let mut names = Vec::new();

        // The sum of projectors onto everything held; its null space is free.
        let (mut sum, symmetry_residual, watch) = if constraints.symmetry.is_empty() {
            (Matrix::zeros(n, n), 0.0, None)
        } else {
            names.push("symmetry".to_string());
            held_by_symmetry(chart, crystal, &constraints.symmetry)?
        };
        for row in linear_rows(chart, constraints, &mut names) {
            let norm = row.iter().map(|(_, x)| x * x).sum::<f64>().sqrt();
            for (i, x) in &row {
                for (j, y) in &row {
                    sum.set(*i, *j, sum.get(*i, *j) + x * y / (norm * norm));
                }
            }
        }
        let (values, vectors) = eigh(ctx, &sum)?;
        let mut linear = Matrix::zeros(n, n);
        let mut linear_rank = 0;
        for (k, value) in values.iter().enumerate() {
            if *value >= FREE {
                continue;
            }
            linear_rank += 1;
            let v = vectors.column(k);
            for i in 0..n {
                for j in 0..n {
                    linear.set(i, j, linear.get(i, j) + v[i] * v[j]);
                }
            }
        }
        // Every held direction is atomic or strain alone, and the symmetry
        // average is block diagonal, so the projector is too and the trace of
        // its atomic block is that block's rank.
        let atomic_trace: f64 = (0..3 * atoms).map(|i| linear.get(i, i)).sum();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "the trace of a projector block is a small non-negative integer"
        )]
        let atomic_rank = (atomic_trace.round().max(0.0) as usize).min(linear_rank);

        let reference = chart.reference();
        let mut held = Vec::new();
        if constraints.fixed_volume {
            held.push(Held::Volume);
        }
        held.extend(
            constraints
                .fixed_ratios
                .iter()
                .map(|[i, j]| Held::Ratio(*i, *j)),
        );
        for (k, (i, j)) in [(1, 2), (0, 2), (0, 1)].into_iter().enumerate() {
            if constraints.fixed_angles[k] {
                held.push(Held::Angle(i, j));
            }
        }
        names.extend(held.iter().map(|h| h.name()));
        let held: Vec<(Held, f64)> = held
            .into_iter()
            .map(|h| (h, h.value(&reference, &IDENTITY)))
            .collect();

        let space = Self {
            linear,
            linear_rank,
            atomic_rank,
            held,
            names,
            operations: constraints.symmetry.len(),
            symmetry_residual,
            watch,
            volume_held: constraints.fixed_volume,
        };
        // Dependence among the curved constraints is a property of the
        // request, found here at the start rather than as a failed step.
        space.tangent(chart, &chart.origin()).map_err(|_| {
            invalid(
                "cell.constraints",
                format!(
                    "contradictory or redundant constraints: among {} one is already determined \
                     by the rest at the starting cell",
                    space.names.join(", ")
                ),
            )
        })?;
        if space.free_dimension() == 0 {
            return Err(invalid(
                "cell.constraints",
                format!(
                    "the constraints {} leave no coordinate free",
                    space.names.join(", ")
                ),
            ));
        }
        Ok(space)
    }

    fn free_dimension(&self) -> usize {
        self.linear_rank - self.held.len()
    }

    /// How far the structure has moved off the supplied group since the
    /// start; `None` without symmetry operations.
    pub(super) fn symmetry_drift(&self, configuration: &Configuration) -> Option<Drift> {
        self.watch.as_ref().map(|watch| watch.drift(configuration))
    }

    /// The Jacobian of the held values inside the linear subspace at `q`: one
    /// projected row per held function, with the norm of the row before
    /// projection.
    fn rows(&self, chart: &Chart, q: &[f64]) -> Result<Vec<(Vec<f64>, f64)>> {
        let n = chart.dimension();
        let cell = n - 6;
        let f = chart.deformation(q);
        let reference = chart.reference();
        let mut out = Vec::with_capacity(self.held.len());
        for (held, _) in &self.held {
            let six = held
                .row(&reference, &f)
                .ok_or_else(|| numeric("singular deformation in a held cell function"))?
                .map(|x| x / chart.cell_length());
            let mut row = vec![0.0; n];
            for (i, value) in row.iter_mut().enumerate() {
                *value = (0..6).map(|k| self.linear.get(i, cell + k) * six[k]).sum();
            }
            out.push((row, norm(&six)));
        }
        Ok(out)
    }

    /// An orthonormal basis of the curved constraints' rows at `q`.
    fn tangent(&self, chart: &Chart, q: &[f64]) -> Result<Vec<Vec<f64>>> {
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(self.held.len());
        for (mut row, raw) in self.rows(chart, q)? {
            for earlier in &basis {
                let overlap = inner(&row, earlier);
                for (x, e) in row.iter_mut().zip(earlier) {
                    *x -= overlap * e;
                }
            }
            let size = norm(&row);
            if size <= DEPENDENT * raw || size == 0.0 {
                return Err(numeric(
                    "a held cell function became dependent on the other constraints",
                ));
            }
            for x in &mut row {
                *x /= size;
            }
            basis.push(row);
        }
        Ok(basis)
    }

    /// The projector onto the free directions at `q`.
    pub(super) fn projector(&self, chart: &Chart, q: &[f64]) -> Result<Matrix<f64>> {
        let n = chart.dimension();
        let mut out = self.linear.clone();
        for w in self.tangent(chart, q)? {
            for i in 0..n {
                if w[i] == 0.0 {
                    continue;
                }
                for j in 0..n {
                    out.set(i, j, out.get(i, j) - w[i] * w[j]);
                }
            }
        }
        Ok(out)
    }

    /// Largest residual of a held function at `q`.
    pub(super) fn violation(&self, chart: &Chart, q: &[f64]) -> f64 {
        let f = chart.deformation(q);
        let reference = chart.reference();
        self.held.iter().fold(0.0_f64, |m, (h, target)| {
            m.max((h.value(&reference, &f) - target).abs())
        })
    }

    /// Pull `q` back onto the curved constraints, moving inside the linear
    /// subspace only.
    pub(super) fn restore(&self, chart: &Chart, mut q: Vec<f64>) -> Result<Vec<f64>> {
        if self.held.is_empty() {
            chart.configuration(&q)?;
            return Ok(q);
        }
        let reference = chart.reference();
        for _ in 0..RESTORE_ITERATIONS {
            let f = chart.configuration(&q)?.deformation;
            let residual: Vec<f64> = self
                .held
                .iter()
                .map(|(h, target)| target - h.value(&reference, &f))
                .collect();
            if residual.iter().all(|r| r.abs() <= RESTORE_TOLERANCE) {
                return Ok(q);
            }
            let rows: Vec<Vec<f64>> = self.rows(chart, &q)?.into_iter().map(|r| r.0).collect();
            let k = rows.len();
            let mut gram = vec![vec![0.0; k]; k];
            for i in 0..k {
                for j in 0..k {
                    gram[i][j] = inner(&rows[i], &rows[j]);
                }
            }
            let multipliers = solve(gram, residual)
                .ok_or_else(|| numeric("held cell functions are dependent at a trial cell"))?;
            for (row, multiplier) in rows.iter().zip(&multipliers) {
                for (x, r) in q.iter_mut().zip(row) {
                    *x += multiplier * r;
                }
            }
        }
        Err(numeric(
            "a held volume, ratio or angle could not be restored after a step",
        ))
    }

    pub(super) fn report(
        &self,
        chart: &Chart,
        q: &[f64],
        volume_drift: Option<f64>,
        held_force: f64,
        held_stress: f64,
        symmetry_drift: f64,
    ) -> ConstraintReport {
        let free = self.free_dimension();
        let free_internal = self.atomic_rank.min(free);
        ConstraintReport {
            held: self.names.clone(),
            free_dimension: free,
            free_internal,
            free_strain: free - free_internal,
            symmetry_operations: self.operations,
            symmetry_residual: self.symmetry_residual,
            symmetry_drift,
            volume_drift,
            max_violation: self.violation(chart, q),
            held_force,
            held_stress,
        }
    }
}

/// The directions the operations hold, `1 − P` with `P` their average, how
/// far the start misses them, and what the walk watches at every structure.
fn held_by_symmetry(
    chart: &Chart,
    crystal: &Crystal,
    operations: &[Operation],
) -> Result<(Matrix<f64>, f64, Option<Watch>)> {
    let n = chart.dimension();
    let group = symmetrizer(chart, crystal, operations)?;
    let mut complement = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let identity = f64::from(u8::from(i == j));
            complement.set(i, j, identity - group.average.get(i, j));
        }
    }
    let reference = chart.reference();
    let watch = Watch {
        defects: operations
            .iter()
            .map(|operation| Watch::defect(operation, &reference))
            .collect(),
        operations: operations.to_vec(),
        images: group.images,
        start: crystal.fractional.clone(),
    };
    Ok((complement, group.residual, Some(watch)))
}

/// The linear held directions, each a sparse vector in the chart's coordinates.
fn linear_rows(
    chart: &Chart,
    constraints: &Constraints,
    names: &mut Vec<String>,
) -> Vec<Vec<(usize, f64)>> {
    let atoms = chart.atoms();
    let cell = 3 * atoms;
    let mut rows = Vec::new();
    // The energy is flat along a rigid shift, and a net force — which a real
    // engine returns as noise — would otherwise be followed for ever. A shift
    // along lattice vector j is still free exactly when no atom has its j-th
    // fractional coordinate held, so those shifts are removed, as the
    // molecular driver removes its rigid-body modes.
    let mut pinned = [!constraints.fixed_atoms.is_empty(); 3];
    for held in &constraints.fixed_fractional {
        for (pin, axis) in pinned.iter_mut().zip(held.axes) {
            *pin |= axis;
        }
    }
    if pinned.contains(&false) {
        names.push("translation".to_string());
    }
    let reference = chart.reference();
    for (vector, pin) in reference.iter().zip(pinned) {
        if !pin {
            rows.push(
                (0..atoms)
                    .flat_map(|a| (0..3).map(move |k| (3 * a + k, vector[k])))
                    .collect(),
            );
        }
    }
    if !constraints.fixed_atoms.is_empty() {
        names.push("fixed_atoms".to_string());
    }
    for atom in &constraints.fixed_atoms {
        for axis in 0..3 {
            rows.push(vec![(3 * atom + axis, 1.0)]);
        }
    }
    if !constraints.fixed_fractional.is_empty() {
        names.push("fixed_fractional".to_string());
    }
    for held in &constraints.fixed_fractional {
        for axis in 0..3 {
            if held.axes[axis] {
                // s_axis = (row `axis` of (A₀ᵀ)⁻¹) · u.
                let row = chart.to_fractional()[axis];
                rows.push((0..3).map(|k| (3 * held.atom + k, row[k])).collect());
            }
        }
    }
    if constraints.strain_mask.iter().any(|held| *held) {
        names.push("strain_mask".to_string());
    }
    for (k, held) in constraints.strain_mask.iter().enumerate() {
        if *held {
            rows.push(vec![(cell + k, 1.0)]);
        }
    }
    if constraints.fixed_shape {
        names.push("fixed_shape".to_string());
        // Everything in the strain orthogonal to the uniform dilation
        // (1, 1, 1, 0, 0, 0): two deviatoric diagonals and the three shears.
        rows.push(vec![(cell, 1.0), (cell + 1, -1.0)]);
        rows.push(vec![(cell, 1.0), (cell + 1, 1.0), (cell + 2, -2.0)]);
        for k in 3..6 {
            rows.push(vec![(cell + k, 1.0)]);
        }
    }
    rows
}

/// The Cartesian form of an operation, or why it is not one of the lattice.
fn cartesian(chart: &Chart, operation: &Operation) -> std::result::Result<Mat3, &'static str> {
    let w = &operation.rotation;
    let finite = w
        .iter()
        .flatten()
        .chain(&operation.translation)
        .all(|x| x.is_finite());
    let integer = w
        .iter()
        .flatten()
        .all(|x| (x - x.round()).abs() <= SYMMETRY_TOLERANCE);
    if !(finite && integer) {
        return Err(
            "is not an integer matrix in the lattice basis, so it does not map the lattice \
             onto itself",
        );
    }
    // r = A₀ᵀ s, so the Cartesian operation is A₀ᵀ W (A₀ᵀ)⁻¹.
    let to_cartesian = transpose(&chart.reference());
    let rotation = product(&product(&to_cartesian, w), chart.to_fractional());
    let gram = product(&transpose(&rotation), &rotation);
    if super::max_difference(&gram, &IDENTITY) > SYMMETRY_TOLERANCE {
        return Err("is not an isometry of the starting lattice");
    }
    Ok(rotation)
}

/// The atom of the same species an operation carries atom `a` onto, and the
/// distance in Bohr by which it misses.
fn image(
    crystal: &Crystal,
    to_cartesian: &Mat3,
    operation: &Operation,
    a: usize,
) -> Option<(usize, f64)> {
    let moved = apply(&operation.rotation, crystal.fractional[a]);
    let moved = [0, 1, 2].map(|i| moved[i] + operation.translation[i]);
    crystal
        .fractional
        .iter()
        .enumerate()
        .filter(|(b, _)| crystal.species[*b] == crystal.species[a])
        .find_map(|(b, other)| {
            let wrapped = [0, 1, 2].map(|i| {
                let d = moved[i] - other[i];
                d - d.round()
            });
            let miss = length(apply(to_cartesian, wrapped));
            (miss <= SYMMETRY_TOLERANCE).then_some((b, miss))
        })
}

/// A checked group: its average on the chart's coordinates and what it does
/// to the atoms.
pub(super) struct Group {
    /// The average of the operations' action on a displacement of the chart's
    /// coordinates: a projector.
    pub(super) average: Matrix<f64>,
    /// How far the worst operation missed an atom of the start, Bohr.
    pub(super) residual: f64,
    /// For each operation, the atom each atom is carried onto.
    pub(super) images: Vec<Vec<usize>>,
    /// The Cartesian rotation of each operation in the starting cell.
    pub(super) rotations: Vec<Mat3>,
}

/// Check the operations against the start and average them.
pub(super) fn symmetrizer(
    chart: &Chart,
    crystal: &Crystal,
    operations: &[Operation],
) -> Result<Group> {
    let atoms = chart.atoms();
    let n = chart.dimension();
    let cell = 3 * atoms;
    let to_cartesian = transpose(&chart.reference());
    let weight = 1.0 / operations.len() as f64;
    let mut average: Matrix<f64> = Matrix::zeros(n, n);
    let mut worst = 0.0_f64;
    let mut images = Vec::with_capacity(operations.len());
    let mut rotations = Vec::with_capacity(operations.len());
    for (index, operation) in operations.iter().enumerate() {
        let refuse = |message: String| {
            invalid(
                "cell.constraints",
                format!("symmetry operation {index} {message}"),
            )
        };
        let rotation = cartesian(chart, operation).map_err(|m| refuse(m.into()))?;
        let mut taken = vec![false; atoms];
        let mut carried = Vec::with_capacity(atoms);
        for a in 0..atoms {
            let Some((b, miss)) = image(crystal, &to_cartesian, operation, a) else {
                return Err(refuse(format!(
                    "does not map atom {a} onto an atom of the same species"
                )));
            };
            if taken[b] {
                return Err(refuse(format!("maps two atoms onto atom {b}")));
            }
            taken[b] = true;
            carried.push(b);
            worst = worst.max(miss);
            for (i, row) in rotation.iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    let at = (3 * b + i, 3 * a + j);
                    average.set(at.0, at.1, average.get(at.0, at.1) + weight * value);
                }
            }
        }
        // ε → R ε Rᵀ on the six components: column k is the image of the
        // k-th basis tensor.
        for k in 0..6 {
            let mut unit = [0.0; 6];
            unit[k] = 1.0;
            let image = product(&product(&rotation, &from_six(&unit)), &transpose(&rotation));
            for (i, value) in to_six(&image).iter().enumerate() {
                let at = (cell + i, cell + k);
                average.set(at.0, at.1, average.get(at.0, at.1) + weight * value);
            }
        }
        images.push(carried);
        rotations.push(rotation);
    }
    let square = average.matmul(&average)?;
    let mut defect = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            defect = defect.max((square.get(i, j) - average.get(i, j)).abs());
        }
    }
    if defect > CLOSURE_TOLERANCE {
        return Err(invalid(
            "cell.constraints",
            "the symmetry operations do not form a group: supply every operation, the identity \
             included, not generators"
                .into(),
        ));
    }
    Ok(Group {
        average,
        residual: worst,
        images,
        rotations,
    })
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f64]) -> f64 {
    inner(v, v).sqrt()
}

/// Solve a small dense system by elimination with partial pivoting. `None`
/// when a pivot vanishes.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    let scale = a.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
    for column in 0..n {
        let pivot =
            (column..n).max_by(|x, y| a[*x][column].abs().total_cmp(&a[*y][column].abs()))?;
        if a[pivot][column].abs() <= DEPENDENT * scale || !a[pivot][column].is_finite() {
            return None;
        }
        a.swap(column, pivot);
        b.swap(column, pivot);
        let (above, below) = a.split_at_mut(column + 1);
        let pivot_row = &above[column];
        for (offset, row) in below.iter_mut().enumerate() {
            let factor = row[column] / pivot_row[column];
            for (x, p) in row.iter_mut().zip(pivot_row).skip(column) {
                *x -= factor * p;
            }
            b[column + 1 + offset] -= factor * b[column];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let known: f64 = ((row + 1)..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - known) / a[row][row];
    }
    Some(x)
}
