//! Native rigid torsional scans with independent sampled Fourier-fit checks.
//!
//! The callback owns electronic convergence and rebuilding geometry-dependent
//! objects. These finite grids do not certify a continuum surface, relaxed path,
//! physical accuracy or constant inertia. No external engine is required.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    units::{Angle, Energy},
};
use qemicore_mol::{Molecule, topology::Topology};
use qemicore_tensor::workspace::Reservation;

use super::{Fourier, MAX_HARMONICS, geometry};

/// Maximum points in each of the fitting and midpoint grids.
pub const MAX_POINTS: usize = 513;
/// Samples, coefficients and simultaneous point geometry fit within this owner.
const OWNED_BYTES: u64 = 1 << 20;

mod fit;
pub mod model;
pub mod relaxed;

/// Explicit scan/model controls; no empirical tolerance or symmetry is inferred.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Odd number of fitting points, 5..=513 and at least 2*harmonics+3.
    pub points: usize,
    /// Highest Fourier harmonic, 0..=64. Zero fits a constant only.
    pub harmonics: usize,
    /// Explicit symmetry divisor, 1..=64; incompatible harmonics are zero.
    pub symmetry: u32,
    /// Positive absolute energy tolerance for training, midpoint and closure.
    pub tolerance: Energy,
    /// Positive declared peak of accounted energy-callback allocations, bytes.
    pub callback_workspace_bytes: u64,
}

/// A sampled displacement from the original, unrelaxed molecular geometry.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    /// Right-handed displacement in radians from the same reference geometry.
    pub angle: Angle,
    /// Energy minus the sampled zero-displacement electronic energy, Hartree.
    pub relative_energy: Energy,
    /// Native local projected inertia in electron-mass Bohr squared.
    pub inertia_au: f64,
}

/// Observed finite-grid agreement, not continuum or physical convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Training, independent midpoint and closure discrepancies all pass.
    ObservedAgreement,
    /// At least one sampled discrepancy exceeds the requested tolerance.
    SamplingMismatch,
}

/// Fourier fit to the training grid, relative to the sampled reference energy.
#[derive(Debug, Clone)]
pub struct Potential {
    /// Fitted constant, not an inferred potential minimum.
    offset: Energy,
    /// Ordered cosine/sine pairs for harmonics 1..=the requested maximum.
    coefficients: Vec<[Energy; 2]>,
}

impl Potential {
    /// Borrow the native spectrum solver's potential view. Check scan status
    /// separately; possession of coefficients does not certify fit quality.
    pub fn fourier(&self) -> Fourier<'_> {
        Fourier {
            offset: self.offset,
            coefficients: &self.coefficients,
        }
    }

    /// Evaluate the fitted surface at a finite angle within one turn.
    ///
    /// # Errors
    /// Refuses invalid angles or nonrepresentable fitted arithmetic.
    pub fn evaluate(&self, angle: Angle) -> Result<Energy> {
        let theta = angle.as_radians();
        if !theta.is_finite() || theta.abs() > std::f64::consts::TAU {
            return Err(invalid(
                "evaluation angle must be finite and within one turn",
            ));
        }
        let mut value = self.offset.as_hartree();
        for (i, pair) in self.coefficients.iter().enumerate() {
            let (s, c) = ((i + 1) as f64 * theta).sin_cos();
            value = finite(value + pair[0].as_hartree() * c + pair[1].as_hartree() * s)?;
        }
        Ok(Energy::hartree(finite(value)?))
    }
}

/// Measured fit/closure errors and sampled inertia variation.
#[derive(Debug, Clone, Copy)]
pub struct Diagnostics {
    /// Largest absolute training-grid energy residual, Hartree.
    pub training_error: Energy,
    /// Largest absolute midpoint-grid energy residual, Hartree.
    pub midpoint_error: Energy,
    /// Absolute difference between freshly evaluated 2π and zero energies.
    pub closure_error: Energy,
    /// Zero-displacement local inertia, in electron-mass Bohr squared.
    pub reference_inertia_au: f64,
    /// Smallest inertia across both grids and closure.
    pub minimum_inertia_au: f64,
    /// Largest inertia across both grids and closure.
    pub maximum_inertia_au: f64,
    /// (Maximum-minimum)/reference; diagnostic only, not silently accepted.
    pub relative_inertia_span: f64,
}

/// Full sampled evidence. Returned arrays become caller-owned after the call.
#[derive(Debug, Clone)]
pub struct Scan {
    /// Exact controls used for sampling and acceptance.
    pub settings: Settings,
    /// Fitting/held-out/closure agreement or explicit mismatch.
    pub status: Status,
    /// Zero-displacement electronic energy; not assumed to be a minimum.
    pub reference_energy: Energy,
    /// Uniform fitting grid in increasing angle order, beginning at zero.
    pub training: Vec<Sample>,
    /// Independent midpoint grid in increasing angle order.
    pub midpoints: Vec<Sample>,
    /// Fresh full-turn sample, excluded from coefficient fitting.
    pub closure: Sample,
    /// Training-grid Fourier coefficients, even when diagnostics reject them.
    pub potential: Potential,
    /// Measured discrepancies and local inertia range.
    pub diagnostics: Diagnostics,
}

impl Scan {
    /// Require observed sampled agreement, retaining all evidence on success.
    ///
    /// # Errors
    /// A rejected finite-grid fit returns `TARGET_UNREACHABLE`.
    pub fn into_accepted(self) -> Result<Self> {
        if self.status == Status::ObservedAgreement {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "torsional training, midpoint and closure agreement".into(),
                achieved: format!("{:?}", self.diagnostics),
            })
        }
    }
}

/// Funded peak: owned records plus maximum of geometry and callback scratch.
///
/// # Errors
/// Refuses malformed controls or overflowing workspace arithmetic.
pub fn workspace_bytes(settings: Settings) -> Result<u64> {
    if !(5..=MAX_POINTS).contains(&settings.points)
        || settings.points.is_multiple_of(2)
        || settings.harmonics > MAX_HARMONICS
        || settings.points < 2 * settings.harmonics + 3
        || !(1..=64).contains(&settings.symmetry)
        || !settings.tolerance.as_hartree().is_finite()
        || settings.tolerance.as_hartree() <= 0.
        || settings.callback_workspace_bytes == 0
    {
        return Err(invalid(
            "expected odd 5..=513 points, 0..=64 harmonics with oversampling, symmetry 1..=64 and positive finite tolerance/callback quota",
        ));
    }
    OWNED_BYTES
        .checked_add(
            settings
                .callback_workspace_bytes
                .max(geometry::WORKSPACE_BYTES),
        )
        .ok_or_else(|| invalid("scan workspace overflow"))
}

/// Scan rigid rotations from one reference and fit/check a periodic potential.
/// The callback must rebuild all geometry-dependent objects and return a
/// converged Hartree energy. Its allocations use a separately capped, funded
/// context. The same callback is evaluated at both grids and fresh closure.
///
/// # Errors
/// Propagates geometry/callback, memory and cancellation errors. Refuses malformed
/// controls and nonfinite arithmetic; returns no partial scan on those failures.
/// A finite but poor fit instead returns [`Status::SamplingMismatch`].
pub fn run<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    axis: [usize; 2],
    masses_u: &[f64],
    settings: Settings,
    energy: F,
) -> Result<Scan>
where
    F: Fn(&Ctx, &Molecule) -> Result<Energy>,
{
    ctx.check_cancelled()?;
    let workspace = ctx.reserve_memory(workspace_bytes(settings)?)?;
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let sampler = Sampler {
        ctx: &workspace,
        molecule,
        topology,
        axis,
        masses_u,
        quota: settings.callback_workspace_bytes,
        energy,
    };
    let mut training = Vec::with_capacity(settings.points);
    let mut midpoints = Vec::with_capacity(settings.points);
    let (reference_energy, first) = sampler.at(0., None)?;
    training.push(first);
    for i in 1..settings.points {
        training.push(
            sampler
                .at(
                    std::f64::consts::TAU * i as f64 / settings.points as f64,
                    Some(reference_energy),
                )?
                .1,
        );
    }
    for i in 0..settings.points {
        midpoints.push(
            sampler
                .at(
                    std::f64::consts::TAU * (i as f64 + 0.5) / settings.points as f64,
                    Some(reference_energy),
                )?
                .1,
        );
    }
    let closure = sampler.at(std::f64::consts::TAU, Some(reference_energy))?.1;
    let potential = fit::project(&training, settings)?;
    let diagnostics = fit::diagnose(&training, &midpoints, closure, &potential)?;
    let status = if [
        diagnostics.training_error,
        diagnostics.midpoint_error,
        diagnostics.closure_error,
    ]
    .iter()
    .all(|e| e.as_hartree() <= settings.tolerance.as_hartree())
    {
        Status::ObservedAgreement
    } else {
        Status::SamplingMismatch
    };
    workspace.check_cancelled()?;
    Ok(Scan {
        settings,
        status,
        reference_energy,
        training,
        midpoints,
        closure,
        potential,
        diagnostics,
    })
}

struct Sampler<'a, F> {
    ctx: &'a Ctx,
    molecule: &'a Molecule,
    topology: &'a Topology,
    axis: [usize; 2],
    masses_u: &'a [f64],
    quota: u64,
    energy: F,
}

impl<F: Fn(&Ctx, &Molecule) -> Result<Energy>> Sampler<'_, F> {
    fn at(&self, theta: f64, reference: Option<Energy>) -> Result<(Energy, Sample)> {
        self.ctx.check_cancelled()?;
        let angle = Angle::radians(theta);
        let moved = geometry::run(
            self.ctx,
            self.molecule,
            self.topology,
            self.axis,
            self.masses_u,
            angle,
        )?;
        let child = self.ctx.reserve_memory(self.quota)?;
        let energy = (self.energy)(&child, &moved.molecule)?;
        self.ctx.check_cancelled()?;
        finite(energy.as_hartree())?;
        let relative = finite(energy.as_hartree() - reference.unwrap_or(energy).as_hartree())?;
        Ok((
            energy,
            Sample {
                angle,
                relative_energy: Energy::hartree(relative),
                inertia_au: moved.inertia_au,
            },
        ))
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor.scan".into(),
        message: message.into(),
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "thermo.rotor.scan".into(),
            message: "nonfinite scan energy or fit arithmetic".into(),
        })
    }
}

#[cfg(test)]
mod tests;
