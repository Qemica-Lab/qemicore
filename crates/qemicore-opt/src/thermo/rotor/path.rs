//! Local constrained curvature and relaxed-path response from supplied derivatives.
//!
//! Differentiate g = lambda C using L = H(E) - lambda H(q): C t = 1 and
//! Z^T L t = 0. A resolved positive free block is required before computing a
//! metric. This is local supplied-derivative evidence, not basin certification.

use crate::{
    internal::{self, Coordinates, Primitive, second_order},
    project::RigidModes,
};
use qemicore_common::{QError, Result, ctx::Ctx, units::Angle};
use qemicore_mol::{Molecule, molecule::validate_masses};
use qemicore_tensor::{dense::Matrix, linalg::eigh, workspace::Reservation};

mod algebra;
use algebra::{dot, finite, maximum};

/// Complete funded peak for at most 32 atoms, including native derivatives.
pub const WORKSPACE_BYTES: u64 = 8 << 20;
const OWNED_BYTES: u64 = 4 << 20;
const ALGEBRA_TOLERANCE: f64 = 1e-9;

/// Explicit acceptance thresholds; no accuracy is inferred for input derivatives.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Maximum component of g - lambda C, Hartree/Bohr, positive.
    pub stationarity_tolerance: f64,
    /// Positive absolute free-curvature floor, Hartree/Bohr squared.
    pub curvature_floor: f64,
    /// Positive relative floor against largest absolute free curvature, at most one.
    pub relative_curvature_floor: f64,
    /// Positive relative Lagrangian rigid-Hessian tolerance, at most one.
    pub hessian_tolerance: f64,
}

impl Settings {
    /// Validate thresholds independently of the supplied molecular derivatives.
    ///
    /// # Errors
    /// Refuses nonpositive/nonfinite thresholds or relative thresholds above one.
    pub fn validate(self) -> Result<()> {
        if [
            self.stationarity_tolerance,
            self.curvature_floor,
            self.relative_curvature_floor,
            self.hessian_tolerance,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.)
            || self.relative_curvature_floor > 1.
            || self.hessian_tolerance > 1.
        {
            return Err(invalid(
                "expected positive finite tolerances and relative tolerances at most one",
            ));
        }
        Ok(())
    }
}

/// Local free-curvature character of the supplied constrained derivatives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Every free eigenvalue exceeds the requested and numerical floors.
    ResolvedMinimum,
    /// A free eigenvalue is below minus the requested floor.
    NegativeCurvature,
    /// No resolved negative direction, but at least one free mode is too soft.
    Unresolved,
}

/// Local kinetic metric for increasing absolute dihedral, not seed displacement.
#[derive(Debug, Clone)]
pub struct Metric {
    /// Zero-total-linear/angular-momentum tangent, Bohr/radian, in atom order.
    pub tangent: Vec<[f64; 3]>,
    /// Mass-weighted squared tangent, electron-mass Bohr squared.
    pub inertia_au: f64,
    /// Absolute residual of C t = 1 after mass projection.
    pub coordinate_residual: f64,
    /// Maximum free component of L t, divided by max_abs(L) * max_abs(t).
    /// Approximate input rigid invariance can dominate this diagnostic.
    pub response_residual: f64,
}

/// Audited local result; returned storage becomes caller-owned after the call.
#[derive(Debug, Clone)]
pub struct Analysis {
    /// Exact requested thresholds.
    pub settings: Settings,
    /// Explicit absolute dihedral's four indices.
    pub torsion: [usize; 4],
    /// Absolute dihedral in radians.
    pub angle: Angle,
    /// Multiplier in g = lambda C, Hartree/radian.
    pub multiplier: f64,
    /// Maximum component of g - lambda C, Hartree/Bohr.
    pub stationarity_residual: f64,
    /// Maximum L_ij - L_ji magnitude before symmetric averaging, Hartree/Bohr².
    /// Included in the numerical floor; not a bound on derivative error.
    pub lagrangian_asymmetry: f64,
    /// max_abs(L (I-P_rigid)) / max_abs(L); zero for zero L.
    pub rigid_hessian_residual: f64,
    /// Numerical resolution floor from audited eigenpairs and floating-point scale.
    /// This conservative numerical policy is not an outward-rounded certificate.
    pub numerical_curvature_floor: f64,
    /// Maximum of requested absolute/relative and numerical curvature floors.
    pub curvature_threshold: f64,
    /// All 3N-7 ascending free Cartesian curvatures, Hartree/Bohr squared.
    pub curvatures: Vec<f64>,
    /// Largest normalized free-Hessian eigensystem residual.
    pub eigen_residual: f64,
    /// Resolved minimum, negative curvature or unresolved softness.
    pub status: Status,
    /// Present only for a resolved local minimum; never a constant-inertia model.
    pub metric: Option<Metric>,
}

impl Analysis {
    /// Require resolved positive curvature and its local metric.
    ///
    /// # Errors
    /// Negative or unresolved free curvature returns `TARGET_UNREACHABLE`.
    pub fn into_metric(self) -> Result<Metric> {
        self.metric.ok_or_else(|| {
            unreachable("resolved constrained minimum", format!("{:?}", self.status))
        })
    }
}

/// Classify a constrained stationary geometry and differentiate its local path.
/// Inputs are a raw Hartree/Bohr gradient, raw Hartree/Bohr-squared Hessian and
/// explicit masses in u. No topology or electronic state is inferred. A supplied
/// approximate Hessian remains approximate even when all algebraic checks pass.
///
/// # Errors
/// Invalid controls/geometry/derivatives, failed stationarity or rigid consistency,
/// unresolved algebra, memory and cancellation return no partial result.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    torsion: [usize; 4],
    masses_u: &[f64],
    gradient: &[[f64; 3]],
    hessian: &Matrix<f64>,
    settings: Settings,
) -> Result<Analysis> {
    ctx.check_cancelled()?;
    validate(molecule, masses_u, gradient, hessian, settings)?;
    let workspace = ctx.reserve_memory(WORKSPACE_BYTES)?;
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let ctx = &workspace;
    let algebra::Local {
        angle,
        row,
        multiplier,
        stationarity_residual,
        asymmetry,
        lagrangian,
        scale,
    } = algebra::local(ctx, molecule, torsion, gradient, hessian, settings)?;
    let norm = finite(dot(&row, &row))?;
    let normalized = algebra::normalized_geometry(molecule)?;
    let rigid = RigidModes::of(&normalized);
    if rigid.count() != 6 || rigid.rigid_fraction(&row) > 1e-20 {
        return Err(invalid(
            "unresolved external modes or non-invariant torsion row",
        ));
    }
    let rigid_hessian_residual = algebra::rigid_residual(&lagrangian, &rigid)?;
    if rigid_hessian_residual > settings.hessian_tolerance {
        return Err(unreachable(
            "Lagrangian rigid-Hessian consistency",
            rigid_hessian_residual.to_string(),
        ));
    }
    let modes = rigid.with_rows(&[row.iter().map(|c| c / norm.sqrt()).collect()]);
    let basis = algebra::free_basis(&modes)?;
    let free = basis.transpose().matmul(&lagrangian.matmul(&basis)?)?;
    let (values, vectors) = eigh(ctx, &free)?;
    let eigen_residual = algebra::eigen_audit(&free, &values, &vectors)?;
    let curvatures: Vec<_> = values
        .iter()
        .map(|v| finite(v * scale))
        .collect::<Result<_>>()?;
    let numerical_curvature_floor = finite(
        4. * values.len() as f64
            * (1. + maximum(&values)?)
            * (eigen_residual * scale)
                .max(16. * f64::EPSILON * scale.max(hessian.max_abs()))
                .max(asymmetry),
    )?;
    let threshold = numerical_curvature_floor
        .max(settings.curvature_floor)
        .max(finite(
            settings.relative_curvature_floor * maximum(&curvatures)?,
        )?);
    let status = if curvatures[0] < -threshold {
        Status::NegativeCurvature
    } else if curvatures[0] <= threshold {
        Status::Unresolved
    } else {
        Status::ResolvedMinimum
    };
    let metric = if status == Status::ResolvedMinimum {
        let tangent = algebra::response(&row, &lagrangian, &basis, &values, &vectors)?;
        Some(algebra::metric(
            &normalized,
            masses_u,
            &row,
            &lagrangian,
            &modes,
            &tangent,
            settings,
        )?)
    } else {
        None
    };
    ctx.check_cancelled()?;
    Ok(Analysis {
        settings,
        torsion,
        angle,
        multiplier,
        stationarity_residual,
        lagrangian_asymmetry: asymmetry,
        rigid_hessian_residual,
        numerical_curvature_floor,
        curvature_threshold: threshold,
        curvatures,
        eigen_residual,
        status,
        metric,
    })
}

fn validate(
    molecule: &Molecule,
    masses: &[f64],
    gradient: &[[f64; 3]],
    hessian: &Matrix<f64>,
    settings: Settings,
) -> Result<()> {
    settings.validate()?;
    if !(4..=internal::MAX_ATOMS).contains(&molecule.len()) {
        return Err(invalid("expected 4..=32 atoms"));
    }
    molecule.validate()?;
    validate_masses(molecule, masses)?;
    let n = 3 * molecule.len();
    if gradient.len() != molecule.len()
        || gradient.iter().flatten().any(|x| !x.is_finite())
        || hessian.rows() != n
        || hessian.cols() != n
        || !hessian.all_finite()
    {
        return Err(invalid(
            "expected finite atom-ordered gradient and 3N-square Hessian",
        ));
    }
    if !hessian.is_symmetric(1e-12 * hessian.max_abs()) {
        return Err(invalid("expected symmetric raw energy Hessian"));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor.path".into(),
        message: message.into(),
    }
}
fn unreachable(target: &str, achieved: String) -> QError {
    QError::TargetUnreachable {
        target: target.into(),
        achieved,
    }
}

#[cfg(test)]
mod tests;
