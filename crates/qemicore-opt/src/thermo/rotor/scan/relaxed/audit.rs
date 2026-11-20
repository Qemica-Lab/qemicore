//! Fresh local curvature and path-metric evidence over a complete relaxed grid.
//! Source status, potential and optimizer summaries are deliberately not trusted.
//! Neither finite samples nor local minima certify a continuous or global branch.

use super::{Scan, Status, finite, fit};
use crate::{align, thermo::rotor::path};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{Angle, Energy, Length},
};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod validate;

// 1027 points * (96 tangent + 89 curvature scalars + bounded records), plus
// one 96-square returned Hessian and small fit/alignment scratch, < four MiB.
const OWNED_BYTES: u64 = 4 << 20;

/// Explicit derivative-consistency, local-curvature and metric-closure controls.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Local constrained-stationarity and curvature thresholds.
    pub path: path::Settings,
    /// Positive absolute fresh versus stored energy tolerance, Hartree.
    pub energy_tolerance: Energy,
    /// Positive maximum raw gradient component difference, Hartree/Bohr.
    pub gradient_tolerance: f64,
    /// Positive relative endpoint inertia tolerance, at most one.
    pub closure_inertia_tolerance: f64,
    /// Positive parent-funded cap for each derivative callback, bytes.
    pub callback_workspace_bytes: u64,
}

/// Fresh derivatives on the exact supplied geometry and the same energy surface.
#[derive(Debug)]
pub struct Derivatives {
    /// Absolute electronic energy, Hartree.
    pub energy: Energy,
    /// Raw atom-ordered gradient, Hartree/Bohr, not projected forces.
    pub gradient: Vec<[f64; 3]>,
    /// Raw symmetric Cartesian energy Hessian, Hartree/Bohr squared.
    pub hessian: Matrix<f64>,
}

/// Fresh evidence for one sampled geometry; no Hessian arrays are retained.
#[derive(Debug, Clone)]
pub struct Point {
    /// Original seed displacement, radians.
    pub displacement: Angle,
    /// Held absolute dihedral, radians.
    pub target: Angle,
    /// Independently rebuilt absolute energy, Hartree.
    pub energy: Energy,
    /// Fresh energy relative to the freshly rebuilt zero-displacement point.
    pub relative_energy: Energy,
    /// Absolute fresh versus source energy defect, Hartree.
    pub energy_difference: Energy,
    /// Maximum absolute fresh versus source raw gradient defect, Hartree/Bohr.
    pub gradient_difference: f64,
    /// Local curvature character and, only when resolved, zero-momentum metric.
    pub analysis: path::Analysis,
}

/// Inertia range over all training, midpoint and full-turn samples.
#[derive(Debug, Clone, Copy)]
pub struct Inertia {
    /// Fresh zero-displacement path inertia, electron-mass Bohr squared.
    pub reference: f64,
    /// Smallest sampled path inertia, electron-mass Bohr squared.
    pub minimum: f64,
    /// Largest sampled path inertia, electron-mass Bohr squared.
    pub maximum: f64,
    /// (maximum - minimum) / reference; not a continuum bound.
    pub relative_span: f64,
}

/// Independently recomputed finite-sample diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct Diagnostics {
    /// Fresh Fourier fit and energy/geometry closure errors.
    pub sampling: super::Diagnostics,
    /// Number of points with resolved negative free curvature.
    pub negative_points: usize,
    /// Number of points with unresolved free curvature.
    pub unresolved_points: usize,
    /// Complete sampled inertia range, present only when every point is resolved.
    pub inertia: Option<Inertia>,
    /// Absolute endpoint inertia difference divided by zero-point inertia.
    /// Present when both endpoints are resolved, even if another point is not.
    pub closure_inertia_error: Option<f64>,
}

/// Caller-owned complete audit, including explicit sampled mismatches.
#[derive(Debug, Clone)]
pub struct Audit {
    /// Exact audit controls.
    pub settings: Settings,
    /// Source grid, optimizer and geometry-closure controls; not optimizer evidence.
    pub scan_settings: super::Settings,
    /// Explicit held atom indices, in source order.
    pub torsion: [usize; 4],
    /// Explicit masses used by every local metric, u.
    pub masses_u: Vec<f64>,
    /// Agreement requires fresh fit/closure, all local minima and inertia closure.
    pub status: Status,
    /// Fresh zero-displacement absolute energy, not an inferred minimum.
    pub reference_energy: Energy,
    /// Fresh evidence in increasing training angle.
    pub training: Vec<Point>,
    /// Fresh evidence in increasing midpoint angle.
    pub midpoints: Vec<Point>,
    /// Independently rebuilt full-turn point, excluded from fitting.
    pub closure: Point,
    /// Newly fitted fresh relative energies, even on sampled mismatch.
    pub potential: super::Potential,
    /// Independent fit, closure, curvature and inertia diagnostics.
    pub diagnostics: Diagnostics,
}

impl Audit {
    /// Require all sampled checks, without inferring a constant-inertia model.
    ///
    /// # Errors
    /// Any sampled mismatch returns `TARGET_UNREACHABLE`.
    pub fn into_accepted(self) -> Result<Self> {
        if self.status == Status::ObservedAgreement {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "relaxed scan fresh curvature and metric agreement".into(),
                achieved: format!("{:?}", self.diagnostics),
            })
        }
    }
}

/// Parent-funded peak for retained evidence and serial callback/path workspaces.
///
/// # Errors
/// Invalid controls or overflowing quota arithmetic.
pub fn workspace_bytes(settings: Settings) -> Result<u64> {
    settings.path.validate()?;
    if [
        settings.energy_tolerance.as_hartree(),
        settings.gradient_tolerance,
        settings.closure_inertia_tolerance,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.)
        || settings.closure_inertia_tolerance > 1.
        || settings.callback_workspace_bytes == 0
    {
        return Err(invalid(
            "expected positive finite tolerances/quota and relative tolerance at most one",
        ));
    }
    OWNED_BYTES
        .checked_add(path::WORKSPACE_BYTES.max(settings.callback_workspace_bytes))
        .ok_or_else(|| invalid("audit workspace overflow"))
}

/// Rebuild derivatives and audit every training, midpoint and closure geometry.
/// Callback storage must respect its funded context. Returned Hessians are consumed
/// one at a time. Source optimizer history and electronic-state tracking are not
/// certified. All points are visited even after a negative/soft-curvature status.
///
/// # Errors
/// Malformed source grids, inconsistent fresh derivatives, native numerical errors,
/// memory exhaustion or cancellation return no partial audit. Finite sampled
/// fit/closure/curvature mismatch instead returns explicit diagnostics.
pub fn run<F>(
    ctx: &Ctx,
    scan: &Scan,
    masses_u: &[f64],
    settings: Settings,
    derivatives: F,
) -> Result<Audit>
where
    F: Fn(&Ctx, &Molecule) -> Result<Derivatives>,
{
    ctx.check_cancelled()?;
    let workspace = ctx.reserve_memory(workspace_bytes(settings)?)?;
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    validate::source(&workspace, scan, masses_u)?;
    let sample = |source: &super::Point, reference: Option<Energy>| -> Result<Point> {
        workspace.check_cancelled()?;
        let fresh = {
            let child = workspace.reserve_memory(settings.callback_workspace_bytes)?;
            let result = derivatives(&child, &source.molecule)?;
            workspace.check_cancelled()?;
            result
        };
        let energy_difference =
            finite(fresh.energy.as_hartree() - source.energy.as_hartree())?.abs();
        if fresh.gradient.len() != source.gradient.len() {
            return Err(invalid(
                "fresh gradient must preserve source atom order and length",
            ));
        }
        let mut gradient_difference: f64 = 0.;
        for (a, b) in fresh
            .gradient
            .iter()
            .flatten()
            .zip(source.gradient.iter().flatten())
        {
            gradient_difference = gradient_difference.max(finite(a - b)?.abs());
        }
        if energy_difference > settings.energy_tolerance.as_hartree()
            || gradient_difference > settings.gradient_tolerance
        {
            return Err(QError::TargetUnreachable {
                target: "fresh scan energy/gradient consistency".into(),
                achieved: format!("energy {energy_difference}, gradient {gradient_difference}"),
            });
        }
        let analysis = path::run(
            &workspace,
            &source.molecule,
            scan.torsion,
            masses_u,
            &fresh.gradient,
            &fresh.hessian,
            settings.path,
        )?;
        Ok(Point {
            displacement: source.displacement,
            target: source.target,
            energy: fresh.energy,
            relative_energy: Energy::hartree(finite(
                fresh.energy.as_hartree() - reference.unwrap_or(fresh.energy).as_hartree(),
            )?),
            energy_difference: Energy::hartree(energy_difference),
            gradient_difference,
            analysis,
        })
    };
    let n = scan.training.len();
    let mut training = Vec::with_capacity(n);
    training.push(sample(&scan.training[0], None)?);
    let reference_energy = training[0].energy;
    for p in &scan.training[1..] {
        training.push(sample(p, Some(reference_energy))?);
    }
    let mut midpoints = Vec::with_capacity(n);
    for p in &scan.midpoints {
        midpoints.push(sample(p, Some(reference_energy))?);
    }
    let closure = sample(&scan.closure, Some(reference_energy))?;
    let potential = fit::project_with(n, scan.settings.scan, |i| {
        (training[i].displacement, training[i].relative_energy)
    })?;
    let (diagnostics, status) = summarize(
        &workspace, scan, &training, &midpoints, &closure, &potential, settings,
    )?;
    workspace.check_cancelled()?;
    Ok(Audit {
        settings,
        scan_settings: scan.settings,
        torsion: scan.torsion,
        masses_u: masses_u.to_vec(),
        status,
        reference_energy,
        training,
        midpoints,
        closure,
        potential,
        diagnostics,
    })
}

fn summarize(
    ctx: &Ctx,
    scan: &Scan,
    training: &[Point],
    midpoints: &[Point],
    closure: &Point,
    potential: &super::Potential,
    settings: Settings,
) -> Result<(Diagnostics, Status)> {
    let aligned = align::superpose(ctx, &scan.training[0].molecule, &scan.closure.molecule)?;
    let sampling = super::Diagnostics {
        training_error: residual(training, potential)?,
        midpoint_error: residual(midpoints, potential)?,
        closure_energy_error: Energy::hartree(closure.relative_energy.as_hartree().abs()),
        closure_rmsd: Length::bohr(finite(align::rmsd(&scan.training[0].molecule, &aligned))?),
    };
    let mut negative_points = 0;
    let mut unresolved_points = 0;
    let mut minimum = f64::INFINITY;
    let mut maximum: f64 = 0.;
    for p in training
        .iter()
        .chain(midpoints)
        .chain(std::iter::once(closure))
    {
        match p.analysis.status {
            path::Status::NegativeCurvature => negative_points += 1,
            path::Status::Unresolved => unresolved_points += 1,
            path::Status::ResolvedMinimum => {
                let value = p
                    .analysis
                    .metric
                    .as_ref()
                    .expect("resolved native path metric")
                    .inertia_au;
                minimum = minimum.min(value);
                maximum = maximum.max(value);
            }
        }
    }
    let endpoints = training[0]
        .analysis
        .metric
        .as_ref()
        .zip(closure.analysis.metric.as_ref());
    let closure_inertia_error = endpoints
        .map(|(a, b)| finite((b.inertia_au - a.inertia_au).abs() / a.inertia_au))
        .transpose()?;
    let inertia = if negative_points + unresolved_points == 0 {
        let reference = training[0]
            .analysis
            .metric
            .as_ref()
            .expect("resolved native path metric")
            .inertia_au;
        Some(Inertia {
            reference,
            minimum,
            maximum,
            relative_span: finite((maximum - minimum) / reference)?,
        })
    } else {
        None
    };
    let status = if inertia.is_some()
        && closure_inertia_error.is_some_and(|x| x <= settings.closure_inertia_tolerance)
        && [
            sampling.training_error,
            sampling.midpoint_error,
            sampling.closure_energy_error,
        ]
        .iter()
        .all(|e| e.as_hartree() <= scan.settings.scan.tolerance.as_hartree())
        && sampling.closure_rmsd.as_bohr() <= scan.settings.closure_rmsd_tolerance.as_bohr()
    {
        Status::ObservedAgreement
    } else {
        Status::SamplingMismatch
    };
    Ok((
        Diagnostics {
            sampling,
            negative_points,
            unresolved_points,
            inertia,
            closure_inertia_error,
        },
        status,
    ))
}

fn residual(points: &[Point], potential: &super::Potential) -> Result<Energy> {
    let mut result: f64 = 0.;
    for p in points {
        result = result.max(
            finite(
                potential.evaluate(p.displacement)?.as_hartree() - p.relative_energy.as_hartree(),
            )?
            .abs(),
        );
    }
    Ok(Energy::hartree(result))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor.scan.relaxed.audit".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
