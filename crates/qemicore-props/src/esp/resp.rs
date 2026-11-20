//! Native explicitly constrained two-stage RESP.
//!
//! [`ensemble`] jointly fits multiple conformers with shared atomic charges.
//!
//! Stage one restrains non-hydrogen charges with a=0.0005. Stage two freezes
//! unselected atoms at their stage-one values and refits selected atoms with
//! a=0.001, with hydrogen charges unrestrained in both stages; b=0.1 e.
//! Equivalence classes share one variable, including its multiplicity in the
//! total-charge constraint and heavy-atom restraint. The minimized objective is
//! `0.5 Σ(V-Aq)² + a Σ_heavy (sqrt(q²+b²)-b)`.
//!
//! The grouped bordered equations follow the
//! [OpenFF implementation notes](https://docs.openforcefield.org/projects/recharge/en/stable/users/resp.html).
//! This implementation calls no external engine. Chemical equivalence and
//! stage-two selection are caller assertions or derived by [`assign_topology`]
//! from explicit labelled bonds, never inferred from coordinates.
//! A standard methyl/methylene selection includes those carbons and their
//! hydrogens; other atoms remain fixed. This is not an AMBER parameterization
//! certificate: the native surface, density and supplied chemical choices matter.

use super::{RESP_MAX_ITERATIONS, RESP_STRENGTH, RESP_TOLERANCE, RESP_WIDTH};
use qemicore_basis::BasisSet;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

pub mod ensemble;
pub mod workspace;

/// Versioned numerical and chemical-input convention.
pub const METHOD: &str = "explicit-two-stage-resp/1";
/// Policy for deriving constraints from an explicitly supplied labelled graph.
pub const TOPOLOGICAL_METHOD: &str = "topological-two-stage-resp/1";
/// Maximum number of atoms in the dense constrained reference solver.
pub const MAX_ATOMS: usize = 256;
/// Stage-two heavy-atom restraint strength, in atomic units.
pub const STAGE_TWO_STRENGTH: f64 = 0.001;
/// Stage-one heavy-atom restraint strength, in atomic units.
pub const STAGE_ONE_STRENGTH: f64 = RESP_STRENGTH;
/// Hyperbolic width, in elementary charges, for both stages.
pub const WIDTH: f64 = RESP_WIDTH;

/// Explicit zero-based chemical choices, without geometry-based inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Settings {
    /// Disjoint same-element classes sharing a charge in stage one.
    pub stage_one_equivalences: Vec<Vec<usize>>,
    /// Atoms refitted in stage two; all others retain stage-one bits.
    /// An empty list skips stage two without a solve.
    pub stage_two_free: Vec<usize>,
    /// Disjoint same-element classes of free atoms sharing a stage-two charge.
    /// Stage-one classes are not implicitly carried into stage two.
    pub stage_two_equivalences: Vec<Vec<usize>>,
}

impl Settings {
    /// Validate atom indices and return sorted, identity-stable lists.
    ///
    /// # Errors
    /// Refuses duplicate/overlapping/out-of-range indices,
    /// singleton or mixed-element classes, frozen members in stage-two classes,
    /// invalid molecules and atom counts above [`MAX_ATOMS`]. Chemical
    /// equivalence itself cannot be established from these lists.
    pub fn canonical(&self, mol: &Molecule) -> Result<Self> {
        let n = mol.atoms.len();
        if n == 0 || n > MAX_ATOMS {
            return Err(invalid("atoms", "expected 1 through 256 atoms"));
        }
        mol.validate()?;
        if mol.atoms.iter().any(|a| {
            !(1..=36).contains(&a.z)
                || [a.position.x, a.position.y, a.position.z]
                    .iter()
                    .any(|v| !v.is_finite())
        }) {
            return Err(invalid(
                "molecule",
                "expected H-Kr atoms with finite bohr coordinates",
            ));
        }
        let free = sorted_indices(&self.stage_two_free, n, "stage_two_free")?;
        Ok(Self {
            stage_one_equivalences: classes(&self.stage_one_equivalences, mol, None)?,
            stage_two_equivalences: classes(&self.stage_two_equivalences, mol, Some(&free))?,
            stage_two_free: free,
        })
    }
}

/// Converged charges and diagnostics of one constrained stage.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage {
    /// Atomic charges in input order, in e.
    pub charges: Vec<f64>,
    /// Number of nonlinear bordered solves performed.
    pub iterations: usize,
    /// Largest/smallest absolute eigenvalue of the last bordered system.
    /// None when stage two was skipped, since no system was solved.
    pub conditioning: Option<f64>,
    /// Potential RMS residual, in Hartree per unit probe charge.
    pub rms: f64,
    /// RMS divided by the sampled potential RMS.
    pub relative_rms: f64,
    /// Maximum scaled nonlinear KKT stationarity residual; not an error bound.
    pub stationarity: f64,
    /// Signed fitted-minus-molecular charge, in e; no post-fit renormalization.
    pub charge_residual: f64,
}

/// Both stages, retaining the precise chemical choices used.
#[derive(Debug, Clone, PartialEq)]
pub struct TwoStage {
    /// Canonical explicit constraints.
    pub settings: Settings,
    /// Number of potential samples shared by both stages.
    pub points: usize,
    /// Weakly restrained first-stage fit.
    pub stage_one: Stage,
    /// Final fit, with selected atoms refitted and all others fixed.
    pub stage_two: Stage,
    /// No atoms were selected; stage two retained stage-one charges without a solve.
    pub stage_two_skipped: bool,
    /// Final point-charge dipole about the centre of nuclear charge, in e bohr.
    pub dipole_au: [f64; 3],
}

/// Constraints and complete graph orbits used for topology-based assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Assignment {
    /// Stage-one equivalents exclude methyl/methylene hydrogens; stage-two
    /// equivalents contain only the selected carbons and hydrogens.
    pub settings: Settings,
    /// Exact graph equivalences, including singleton classes and search work.
    pub orbits: qemicore_mol::topology::Orbits,
}

/// Derive RESP constraints from supplied bonds, charges and isotope labels.
///
/// This is connectivity-only symmetry, not stereochemical perception. Selects
/// neutral four-single-bond CH2/CH3 groups; graph orbits determine equivalence.
/// An empty selection explicitly skips stage two rather than refitting other atoms.
///
/// # Errors
/// Refuses a graph with different ordered elements/charge and propagates exact
/// graph-search exhaustion, memory refusal and cancellation.
pub fn assign_topology(
    ctx: &Ctx,
    mol: &Molecule,
    topology: &qemicore_mol::topology::Topology,
    max_search_nodes: u64,
) -> Result<Assignment> {
    ctx.check_cancelled()?;
    if !mol
        .atoms
        .iter()
        .map(|a| a.z)
        .eq(topology.elements().iter().copied())
        || topology
            .formal_charges()
            .iter()
            .map(|&q| i32::from(q))
            .sum::<i32>()
            != mol.charge
    {
        return Err(invalid(
            "topology",
            "topology must match the molecule's ordered elements and charge",
        ));
    }
    let orbits = topology.orbits(ctx, max_search_nodes)?;
    let free = topology.methyl_methylene();
    let settings = Settings {
        stage_one_equivalences: orbits
            .classes
            .iter()
            .map(|g| {
                g.iter()
                    .copied()
                    .filter(|&i| mol.atoms[i].z != 1 || free.binary_search(&i).is_err())
                    .collect::<Vec<_>>()
            })
            .filter(|g| g.len() > 1)
            .collect(),
        stage_two_equivalences: orbits
            .classes
            .iter()
            .map(|g| {
                g.iter()
                    .copied()
                    .filter(|i| free.binary_search(i).is_ok())
                    .collect::<Vec<_>>()
            })
            .filter(|g| g.len() > 1)
            .collect(),
        stage_two_free: free,
    }
    .canonical(mol)?;
    Ok(Assignment { settings, orbits })
}

/// Fit both stages against a supplied potential in atomic units at bohr points.
///
/// Samples are borrowed and normal equations accumulated in fixed input order;
/// no points-by-atoms matrix is stored. Both stages use exactly these samples.
///
/// # Errors
/// Refuses invalid constraints, nonfinite or nuclear-coincident samples,
/// dimension mismatches, singular systems and unconverged fits. Propagates
/// memory refusal and cancellation; failure never returns a partial fit.
pub fn fit_samples(
    ctx: &Ctx,
    mol: &Molecule,
    points: &[[f64; 3]],
    potential: &[f64],
    settings: &Settings,
) -> Result<TwoStage> {
    ctx.check_cancelled()?;
    let settings = settings.canonical(mol)?;
    if points.is_empty() || points.len() != potential.len() {
        return Err(invalid(
            "samples",
            "expected nonempty equally sized points and potentials",
        ));
    }
    let n = mol.atoms.len();
    let _workspace = Reservation::new(ctx, workspace::sample_bytes(n)?)?;
    let (a, b) = normal_equations(ctx, mol, points, potential)?;
    let (mut stage_one, mut stage_two, stage_two_skipped) =
        fit_normal(ctx, mol, &a, &b, &settings)?;
    diagnostics(ctx, mol, points, potential, &mut stage_one)?;
    diagnostics(ctx, mol, points, potential, &mut stage_two)?;
    let dipole_au = super::charge_dipole(mol, &stage_two.charges);
    if dipole_au.iter().any(|v| !v.is_finite()) {
        return Err(numeric("nonfinite fitted dipole"));
    }
    Ok(TwoStage {
        settings,
        points: points.len(),
        stage_one,
        stage_two,
        stage_two_skipped,
        dipole_au,
    })
}

fn fit_normal(
    ctx: &Ctx,
    mol: &Molecule,
    a: &[f64],
    b: &[f64],
    settings: &Settings,
) -> Result<(Stage, Stage, bool)> {
    let n = mol.atoms.len();
    let all: Vec<_> = (0..n).collect();
    let first = Groups::new(mol, &all, &settings.stage_one_equivalences);
    let stage_one = solve(ctx, mol, a, b, &first, &vec![0.0; n], RESP_STRENGTH)?;
    let second = Groups::new(
        mol,
        &settings.stage_two_free,
        &settings.stage_two_equivalences,
    );
    let stage_two_skipped = settings.stage_two_free.is_empty();
    let stage_two = if stage_two_skipped {
        let mut fixed = stage_one.clone();
        fixed.iterations = 0;
        fixed.conditioning = None;
        fixed.stationarity = 0.0; // There are no free stationarity equations.
        fixed
    } else {
        solve(
            ctx,
            mol,
            a,
            b,
            &second,
            &stage_one.charges,
            STAGE_TWO_STRENGTH,
        )?
    };
    Ok((stage_one, stage_two, stage_two_skipped))
}

/// Generate the native Connolly-surface potential and fit both RESP stages.
///
/// Uses the supplied spin-summed AO density; no SCF or chemistry backend is
/// launched. Native Cartesian/pure shells through l=6 are supported. Existing
/// [`super::esp`] and its single-stage results are unchanged.
///
/// # Errors
/// Propagates the fitting contract, malformed density/basis, missing radii,
/// integral failures, cancellation and memory refusal.
pub fn fit_resp(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    settings: &Settings,
) -> Result<TwoStage> {
    ctx.check_cancelled()?;
    let settings = settings.canonical(mol)?;
    validate_density(mol, basis, density)?;
    let radii = super::exclusion_radii(mol)?;
    // H-Kr radii generate fewer than 4096 points per atom before exclusions.
    // Cover vector capacity, potential buffers and native l<=6 integral scratch.
    let _surface = Reservation::new(ctx, workspace::surface_bytes(mol.len(), 1)?)?;
    let points = super::connolly_points_checked(Some(ctx), mol, &radii)?;
    ctx.check_cancelled()?;
    let potential = super::molecular_potential(ctx, mol, basis, density, &points)?;
    fit_samples(ctx, mol, &points, &potential, &settings)
}

pub(super) fn validate_density(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
) -> Result<()> {
    if basis.shells.len() > 4096 {
        return Err(invalid(
            "basis",
            "native two-stage fitting admits at most 4096 AO functions",
        ));
    }
    for s in &basis.shells {
        if s.atom >= mol.atoms.len()
            || s.l > 6
            || s.exponents.is_empty()
            || s.exponents.len() != s.coefficients.len()
            || s.exponents.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || s.coefficients.iter().any(|v| !v.is_finite())
            || [s.center.x, s.center.y, s.center.z]
                .iter()
                .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "basis",
                "invalid native shell owner, angular momentum, primitives or centre",
            ));
        }
    }
    let n = basis.n_functions();
    if n == 0
        || n > 4096
        || density.rows() != n
        || density.cols() != n
        || !density.all_finite()
        || !density.is_symmetric(1e-9)
    {
        return Err(invalid(
            "density",
            "expected a finite symmetric density matching a nonempty basis",
        ));
    }
    Ok(())
}

fn sorted_indices(input: &[usize], n: usize, field: &str) -> Result<Vec<usize>> {
    if input.len() > n || input.iter().any(|&i| i >= n) {
        return Err(invalid(
            field,
            "atom indices must be in input order, zero-based and in range",
        ));
    }
    let mut result = input.to_vec();
    result.sort_unstable();
    if result.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid(field, "duplicate atom indices are not allowed"));
    }
    Ok(result)
}

fn classes(
    input: &[Vec<usize>],
    mol: &Molecule,
    free: Option<&[usize]>,
) -> Result<Vec<Vec<usize>>> {
    let field = if free.is_some() {
        "stage_two_equivalences"
    } else {
        "stage_one_equivalences"
    };
    let n = mol.atoms.len();
    if input.len() > n / 2 {
        return Err(invalid(field, "too many disjoint equivalence classes"));
    }
    let mut seen = vec![false; n];
    let mut output = Vec::with_capacity(input.len());
    for group in input {
        let group = sorted_indices(group, n, field)?;
        if group.len() < 2 {
            return Err(invalid(field, "each class must contain at least two atoms"));
        }
        for &i in &group {
            if seen[i]
                || mol.atoms[i].z != mol.atoms[group[0]].z
                || free.is_some_and(|f| f.binary_search(&i).is_err())
            {
                return Err(invalid(
                    field,
                    "classes must be disjoint, same-element and, in stage two, free",
                ));
            }
            seen[i] = true;
        }
        output.push(group);
    }
    output.sort();
    Ok(output)
}

fn normal_equations(
    ctx: &Ctx,
    mol: &Molecule,
    points: &[[f64; 3]],
    v: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = mol.atoms.len();
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    let mut row = vec![0.0; n];
    for (k, (&point, &value)) in points.iter().zip(v).enumerate() {
        if k % 256 == 0 {
            ctx.check_cancelled()?;
        }
        if !value.is_finite() || point.iter().any(|v| !v.is_finite()) {
            return Err(invalid("samples", "points and potentials must be finite"));
        }
        for (r, atom) in row.iter_mut().zip(&mol.atoms) {
            let distance = super::distance(point, atom);
            if !distance.is_finite() || distance <= 1e-12 {
                return Err(invalid(
                    "samples",
                    "samples must have finite nonzero distances to every atom",
                ));
            }
            *r = 1.0 / distance;
        }
        for i in 0..n {
            b[i] += value * row[i];
            for j in 0..n {
                a[i * n + j] += row[i] * row[j];
            }
        }
    }
    if a.iter().chain(&b).any(|v| !v.is_finite()) {
        return Err(numeric("nonfinite normal equations"));
    }
    Ok((a, b))
}

struct Groups {
    atom: Vec<Option<usize>>,
    count: Vec<f64>,
    heavy: Vec<f64>,
}
impl Groups {
    fn new(mol: &Molecule, free: &[usize], classes: &[Vec<usize>]) -> Self {
        let n = mol.atoms.len();
        let mut representative: Vec<_> = (0..n).collect();
        for group in classes {
            for &i in group {
                representative[i] = group[0];
            }
        }
        let mut atom = vec![None; n];
        let mut count = Vec::new();
        let mut heavy = Vec::new();
        for &i in free {
            let g = if let Some(g) = atom[representative[i]] {
                g
            } else {
                count.push(0.0);
                heavy.push(0.0);
                count.len() - 1
            };
            atom[i] = Some(g);
            count[g] += 1.0;
            if mol.atoms[i].z != 1 {
                heavy[g] += 1.0;
            }
        }
        Self { atom, count, heavy }
    }

    fn project(&self, a: &[f64], b: &[f64], previous: &[f64], charge: f64) -> (Vec<f64>, Vec<f64>) {
        let n = self.atom.len();
        let m = self.count.len();
        let mut reduced = vec![0.0; m * m];
        let mut rhs = vec![0.0; m + 1];
        rhs[m] = charge;
        for i in 0..n {
            if let Some(g) = self.atom[i] {
                rhs[g] += b[i];
                for j in 0..n {
                    if let Some(h) = self.atom[j] {
                        reduced[g * m + h] += a[i * n + j];
                    } else {
                        rhs[g] -= a[i * n + j] * previous[j];
                    }
                }
            } else {
                rhs[m] -= previous[i];
            }
        }
        (reduced, rhs)
    }
}

fn solve(
    ctx: &Ctx,
    mol: &Molecule,
    a: &[f64],
    b: &[f64],
    groups: &Groups,
    previous: &[f64],
    strength: f64,
) -> Result<Stage> {
    let m = groups.count.len();
    let (normal, rhs) = groups.project(a, b, previous, f64::from(mol.charge));
    if normal.iter().chain(&rhs).any(|v| !v.is_finite()) {
        return Err(numeric("nonfinite reduced system"));
    }
    let mut q = vec![0.0_f64; m];
    for iteration in 1..=RESP_MAX_ITERATIONS {
        ctx.check_cancelled()?;
        let mut bordered = Matrix::zeros(m + 1, m + 1);
        for i in 0..m {
            for j in 0..m {
                bordered.set(i, j, normal[i * m + j]);
            }
            bordered.set(
                i,
                i,
                normal[i * m + i] + strength * groups.heavy[i] / q[i].hypot(RESP_WIDTH),
            );
            bordered.set(i, m, groups.count[i]);
            bordered.set(m, i, groups.count[i]);
        }
        let (solution, conditioning) = super::solve_symmetric(ctx, &bordered, &rhs)?;
        if !conditioning.is_finite() || solution.iter().any(|v| !v.is_finite()) {
            return Err(numeric("nonfinite constrained solution"));
        }
        let moved = q
            .iter()
            .zip(&solution)
            .fold(0.0_f64, |acc, (old, new)| acc.max((old - new).abs()));
        q.copy_from_slice(&solution[..m]);
        let stationarity = stationarity(&normal, &rhs, groups, &solution, strength);
        if iteration > 1 && moved < RESP_TOLERANCE && stationarity <= 1e-9 {
            let charges: Vec<_> = groups
                .atom
                .iter()
                .enumerate()
                .map(|(i, g)| g.map_or(previous[i], |g| q[g]))
                .collect();
            let charge_residual = reduce::sum(&charges) - f64::from(mol.charge);
            if charge_residual.abs() > 1e-9 * (1.0 + f64::from(mol.charge).abs()) {
                return Err(numeric("total charge constraint did not converge"));
            }
            return Ok(Stage {
                charges,
                iterations: iteration,
                conditioning: Some(conditioning),
                rms: 0.0,
                relative_rms: 0.0,
                stationarity,
                charge_residual,
            });
        }
    }
    Err(numeric(
        "two-stage restrained fit did not converge in 100 iterations",
    ))
}

fn stationarity(a: &[f64], rhs: &[f64], groups: &Groups, q: &[f64], strength: f64) -> f64 {
    let m = groups.count.len();
    (0..m).fold(0.0_f64, |worst, i| {
        let aq: f64 = (0..m).map(|j| a[i * m + j] * q[j]).sum();
        let penalty = strength * groups.heavy[i] * q[i] / q[i].hypot(RESP_WIDTH);
        let lambda = groups.count[i] * q[m];
        let residual =
            (aq - rhs[i] + penalty + lambda).abs() / (1.0 + aq.abs() + rhs[i].abs() + lambda.abs());
        if residual.is_finite() {
            worst.max(residual)
        } else {
            f64::INFINITY
        }
    })
}

fn diagnostics(
    ctx: &Ctx,
    mol: &Molecule,
    points: &[[f64; 3]],
    v: &[f64],
    stage: &mut Stage,
) -> Result<(f64, f64)> {
    let mut residual = 0.0;
    let mut reference = 0.0;
    for (i, (&point, &value)) in points.iter().zip(v).enumerate() {
        if i % 256 == 0 {
            ctx.check_cancelled()?;
        }
        let predicted: f64 = mol
            .atoms
            .iter()
            .zip(&stage.charges)
            .map(|(a, q)| q / super::distance(point, a))
            .sum();
        residual += (predicted - value).powi(2);
        reference += value * value;
    }
    if !residual.is_finite() || !reference.is_finite() {
        return Err(numeric("overflowed potential residual or reference norm"));
    }
    stage.rms = (residual / points.len() as f64).sqrt();
    stage.relative_rms = stage.rms
        / (reference / points.len() as f64)
            .sqrt()
            .max(f64::MIN_POSITIVE);
    if !stage.rms.is_finite() || !stage.relative_rms.is_finite() {
        return Err(numeric("nonfinite residual diagnostics"));
    }
    Ok((residual, reference))
}

fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("task.resp.{field}"),
        message: message.into(),
    }
}
fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "props::esp::resp".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    #[test]
    fn overflowing_reference_norm_is_not_reported_as_a_perfect_fit() {
        let mol = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        // Isolate residual reporting: predicted and sampled values are exactly
        // equal and finite, but their squared reference norm overflows.
        let mut stage = Stage {
            charges: vec![1e200],
            iterations: 2,
            conditioning: Some(1.0),
            rms: 0.0,
            relative_rms: 0.0,
            stationarity: 0.0,
            charge_residual: 0.0,
        };
        assert_eq!(
            diagnostics(&Ctx::new(), &mol, &[[1.0, 0.0, 0.0]], &[1e200], &mut stage)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }

    #[test]
    fn native_surface_bound_covers_all_radii_and_preserves_legacy_points() {
        let ctx = Ctx::new();
        for z in 1..=36 {
            let mol = Molecule::new(
                vec![Atom {
                    z,
                    position: Point::bohr(0.0, 0.0, 0.0),
                }],
                0,
                if z % 2 == 0 { 1 } else { 2 },
            )
            .unwrap();
            let radii = super::super::exclusion_radii(&mol).unwrap();
            let points = super::super::connolly_points_checked(Some(&ctx), &mol, &radii).unwrap();
            assert!(points.len() <= 4096);
            let old = super::super::connolly_points(&mol, &radii);
            for (a, b) in points.iter().zip(&old) {
                assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
            }
        }
        ctx.cancel_token().cancel();
        let mol = Molecule::new(
            vec![Atom::new("He", Point::bohr(0.0, 0.0, 0.0)).unwrap()],
            0,
            1,
        )
        .unwrap();
        assert_eq!(
            super::super::connolly_points_checked(Some(&ctx), &mol, &[1.0])
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
    }
}
