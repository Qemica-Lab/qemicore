//! Variable-inertia Fourier models constructed from fresh native scan evidence.
//!
//! This selects the explicit intrinsic one-dimensional operator, not a complete
//! molecular Hamiltonian reduction. Finite sampled agreement is not a continuum,
//! branch, electronic-state or physical-accuracy certificate.

use super::{Angle, Energy, Molecule, Potential, Result, Topology, finite, invalid, relaxed};
use crate::thermo::rotor::{MAX_HARMONICS, variable};
use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::workspace::Reservation;

mod fit;
pub mod refinement;

// Covers a retained maximum relaxed audit (1027 local analyses), model and fit
// scratch after the nested scanner/auditor reservation has been released.
const OWNED_BYTES: u64 = 4 << 20;

/// Inertia fitting controls, separate from the native potential fit controls.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Highest inertia harmonic, 0..=64; requires at least 2*harmonics+3 points.
    pub harmonics: usize,
    /// Positive maximum error divided by the sampled zero-angle inertia, <=1.
    /// Applies independently to training, midpoint, full-turn fit and closure.
    pub relative_tolerance: f64,
}

/// Distinct construction gates; all native source evidence is retained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Source, sampled inertia fit and supported positive envelope all pass.
    ObservedAgreement,
    /// Native energy/geometry/curvature/closure evidence is not accepted.
    SourceMismatch,
    /// At least one sampled inertia fit or endpoint closure error fails.
    InertiaMismatch,
    /// Conservative positivity/conditioning envelope is not supported.
    UnsupportedInertia,
}

/// Sampled fit errors use one reference inertia, not fitted or averaged scales.
#[derive(Debug, Clone, Copy)]
pub struct Diagnostics {
    /// Sampled zero-angle inertia, electron-mass Bohr squared.
    pub reference_inertia_au: f64,
    /// Maximum training residual divided by the reference inertia.
    pub training_error: f64,
    /// Maximum held-out midpoint residual divided by the reference inertia.
    pub midpoint_error: f64,
    /// Full-turn fitted versus observed error divided by the reference inertia.
    pub full_turn_error: f64,
    /// Observed endpoint inertia difference divided by the reference inertia.
    pub closure_error: f64,
    /// Triangle envelope, even when its lower value is nonpositive.
    pub envelope: variable::Bounds,
    /// Separate sampled-fit gate; does not certify the unsampled continuum.
    pub fit_accepted: bool,
    /// Same positivity/conditioning envelope gate as the intrinsic quantizer.
    pub envelope_accepted: bool,
}

/// Owned fitted model, also retained when finite diagnostics reject adoption.
#[derive(Debug, Clone)]
pub struct Model {
    /// Requested inertia controls.
    pub settings: Settings,
    /// Explicit source symmetry, applied to both potential and inertia.
    pub symmetry: u32,
    /// Sampled zero-angle electronic energy, not an inferred minimum.
    pub reference_energy: Energy,
    /// Native fitted energy relative to the sampled electronic reference.
    pub potential: Potential,
    /// Independent sampled inertia evidence and global polynomial envelope.
    pub diagnostics: Diagnostics,
    mean: f64,
    coefficients: Vec<[f64; 2]>,
}

impl Model {
    /// Borrow the intrinsic quantizer's model view. Check construction status
    /// separately; possession of coefficients does not imply model acceptance.
    pub fn inertia(&self) -> variable::Inertia<'_> {
        variable::Inertia {
            mean: self.mean,
            coefficients: &self.coefficients,
        }
    }

    /// Evaluate the polynomial in electron-mass Bohr squared within one turn.
    ///
    /// # Errors
    /// Invalid angle or nonrepresentable arithmetic. A rejected polynomial may
    /// evaluate to a nonpositive value; it is never clipped to a positive value.
    pub fn evaluate_inertia(&self, angle: Angle) -> Result<f64> {
        fit::evaluate(self.inertia(), angle)
    }
}

/// Full fresh source and fitted model; returned allocations become caller-owned.
#[derive(Debug, Clone)]
pub struct Construction<S> {
    /// Combined gate result; never silently substitutes a constant inertia.
    pub status: Status,
    /// Complete fresh native scan or fresh derivative audit.
    pub source: S,
    /// Absent only when the relaxed audit lacks a resolved metric at any point.
    pub model: Option<Model>,
}

impl<S> Construction<S> {
    /// Require every source, fit and positivity gate without discarding evidence.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` for any nonaccepted construction.
    pub fn into_accepted(self) -> Result<Self> {
        if self.status == Status::ObservedAgreement {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "scan-derived variable-inertia model agreement".into(),
                achieved: format!("{:?}", self.status),
            })
        }
    }
}

fn validate(settings: Settings, scan: super::Settings) -> Result<()> {
    if settings.harmonics > MAX_HARMONICS
        || scan.points < 2 * settings.harmonics + 3
        || !settings.relative_tolerance.is_finite()
        || settings.relative_tolerance <= 0.
        || settings.relative_tolerance > 1.
    {
        return Err(invalid(
            "invalid inertia harmonics, oversampling or relative tolerance",
        ));
    }
    Ok(())
}

fn peak(native: u64) -> Result<u64> {
    OWNED_BYTES
        .checked_add(native)
        .ok_or_else(|| invalid("model workspace overflow"))
}

/// Full rigid scanner peak plus retained construction ownership.
///
/// # Errors
/// Refuses malformed native/fit settings or overflowing workspace arithmetic.
pub fn workspace_bytes(scan: super::Settings, settings: Settings) -> Result<u64> {
    validate(settings, scan)?;
    peak(super::workspace_bytes(scan)?)
}

/// Full fresh relaxed auditor peak plus retained construction ownership.
///
/// # Errors
/// Refuses malformed scan/audit/fit settings or overflowing workspace arithmetic.
pub fn relaxed_workspace_bytes(
    scan: relaxed::Settings,
    audit: relaxed::audit::Settings,
    settings: Settings,
) -> Result<u64> {
    relaxed::workspace_bytes(scan)?;
    validate(settings, scan.scan)?;
    peak(relaxed::audit::workspace_bytes(audit)?)
}

/// Construct a variable-inertia model by executing a fresh native rigid scan.
/// No stored status or caller-supplied fitted coefficients are adopted.
///
/// # Errors
/// Invalid input, callback, numerical, resource or cancellation failures return
/// no partial construction. Finite fit/source/envelope mismatches are retained.
pub fn run<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    axis: [usize; 2],
    masses_u: &[f64],
    scan: super::Settings,
    settings: Settings,
    energy: F,
) -> Result<Construction<super::Scan>>
where
    F: Fn(&Ctx, &Molecule) -> Result<Energy>,
{
    ctx.check_cancelled()?;
    let workspace = ctx
        .reserve_memory(workspace_bytes(scan, settings)?)?
        .child("scan_model");
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let source = super::run(&workspace, molecule, topology, axis, masses_u, scan, energy)?;
    let model = fit::build(
        &workspace,
        settings,
        scan,
        source.reference_energy,
        source.potential.clone(),
        |i| source.training[i].inertia_au,
        |i| source.midpoints[i].inertia_au,
        source.closure.inertia_au,
    )?;
    let status = status(
        source.status == super::Status::ObservedAgreement,
        Some(&model),
    );
    finish(&workspace, status, source, Some(model))
}

/// Rebuild the complete relaxed derivative audit before fitting its path inertia.
/// Missing negative/unresolved local metrics retain the audit without a model.
/// Seed displacement and absolute held-dihedral increments share derivative one.
///
/// # Errors
/// Native audit/callback, domain, arithmetic, memory or cancellation failures
/// return no partial construction. Finite mismatches retain all fresh evidence.
///
/// # Panics
/// If the native auditor violates its internal invariant that a complete inertia
/// range has a resolved metric at every sample. Caller-supplied scan summaries
/// cannot establish this invariant; it comes only from the fresh native audit.
pub fn run_relaxed<F>(
    ctx: &Ctx,
    scan: &relaxed::Scan,
    masses_u: &[f64],
    audit: relaxed::audit::Settings,
    settings: Settings,
    derivatives: F,
) -> Result<Construction<relaxed::audit::Audit>>
where
    F: Fn(&Ctx, &Molecule) -> Result<relaxed::audit::Derivatives>,
{
    ctx.check_cancelled()?;
    let workspace = ctx
        .reserve_memory(relaxed_workspace_bytes(scan.settings, audit, settings)?)?
        .child("scan_model");
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let source = relaxed::audit::run(&workspace, scan, masses_u, audit, derivatives)?;
    let model = if source.diagnostics.inertia.is_some() {
        Some(fit::build(
            &workspace,
            settings,
            scan.settings.scan,
            source.reference_energy,
            source.potential.clone(),
            |i| {
                source.training[i]
                    .analysis
                    .metric
                    .as_ref()
                    .expect("fresh complete metrics")
                    .inertia_au
            },
            |i| {
                source.midpoints[i]
                    .analysis
                    .metric
                    .as_ref()
                    .expect("fresh complete metrics")
                    .inertia_au
            },
            source
                .closure
                .analysis
                .metric
                .as_ref()
                .expect("fresh complete metrics")
                .inertia_au,
        )?)
    } else {
        None
    };
    let status = status(
        source.status == relaxed::Status::ObservedAgreement,
        model.as_ref(),
    );
    finish(&workspace, status, source, model)
}

fn status(source_accepted: bool, model: Option<&Model>) -> Status {
    match model {
        _ if !source_accepted => Status::SourceMismatch,
        None => Status::SourceMismatch,
        Some(m) if !m.diagnostics.envelope_accepted => Status::UnsupportedInertia,
        Some(m) if !m.diagnostics.fit_accepted => Status::InertiaMismatch,
        Some(_) => Status::ObservedAgreement,
    }
}

fn finish<S>(
    ctx: &Ctx,
    status: Status,
    source: S,
    model: Option<Model>,
) -> Result<Construction<S>> {
    ctx.progress(None, None, Some(1.));
    ctx.check_cancelled()?;
    Ok(Construction {
        status,
        source,
        model,
    })
}

#[cfg(test)]
mod tests;
