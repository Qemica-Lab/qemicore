//! Cutoff and thermal refinement of supplied intrinsic variable-inertia rotors.
//!
//! Each cutoff retains independent three-grid quadrature evidence. The omitted
//! partition diagnostic follows an arc-length/min-max comparison; it does not
//! bound retained Ritz-level, quadrature, floating-point or thermal-moment errors.

use super::super::{Thermal, refinement as common};
use super::{
    Algebra, Bounds, Ctx, Energy, Fourier, Inertia, Quantization, Result, finite, invalid,
};
use qemicore_common::QError;
use qemicore_tensor::workspace::Reservation;

pub use common::{Changes, MAX_STEPS, MAX_TEMPERATURES, Status, Tolerances};

/// History, temperature arrays and overlapping bounded output spectra.
const OWNED_BYTES: u64 = 1 << 20;

/// Fixed quadrature settings plus an explicit cutoff/temperature schedule.
#[derive(Debug, Clone, Copy)]
pub struct Settings<'a> {
    /// Native baseline controls; cutoff must equal the first scheduled cutoff.
    /// Only cutoff changes. The point count must admit the entire schedule.
    pub quantization: super::Settings,
    /// Three to sixteen strictly increasing cutoffs in 1..=128.
    pub cutoffs: &'a [u32],
    /// One to thirty-two strictly increasing positive temperatures, Kelvin.
    pub temperatures: &'a [f64],
    /// All-temperature observable limits and omitted-partition ratio limit.
    pub tolerances: Tolerances,
}

impl<'a> Settings<'a> {
    fn schedule(self) -> common::Settings<'a> {
        common::Settings {
            cutoffs: self.cutoffs,
            temperatures: self.temperatures,
            tolerances: self.tolerances,
        }
    }

    fn at(self, cutoff: u32) -> super::Settings {
        super::Settings {
            cutoff,
            ..self.quantization
        }
    }
}

/// Evidence for an executed cutoff, including nonaccepted quadrature.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// Executed angular cutoff.
    pub cutoff: u32,
    /// Independent three-grid quadrature status at this cutoff.
    pub quadrature_status: super::Status,
    /// All three quadrature grids.
    pub grids: [usize; 3],
    /// Both entrywise overlap/Hamiltonian and all-level comparisons.
    pub quadrature_changes: [super::Changes; 2],
    /// Generalized residual, weighted normalization and conditioning on each grid.
    pub algebra: [Algebra; 3],
    /// Ground energy excluding the supplied potential constant, Hartree.
    pub relative_ground_energy: f64,
    /// Final-grid ordinary orthonormal eigenpair residual, Hartree.
    pub eigenpair_residual: f64,
    /// All-temperature maxima versus the previous cutoff; absent at baseline.
    pub changes: Option<Changes>,
    /// Maximum log of modeled omitted/retained partition ratio over temperatures.
    /// Not an outward-rounded or total-error bound.
    pub log_tail_ratio_bound: f64,
    /// Consecutive passing intervals; reset by any failed gate.
    pub stable_intervals: u8,
}

/// Complete executed history and the final quantization, including exhaustion.
#[derive(Debug)]
pub struct Refinement {
    /// Observed convergence or explicit cutoff exhaustion.
    pub status: Status,
    /// Full requested schedule, including unexecuted cutoffs after early success.
    pub requested_cutoffs: Vec<u32>,
    /// Requested temperatures, Kelvin, in supplied order.
    pub temperatures: Vec<f64>,
    /// Exact requested comparison/tail tolerances.
    pub tolerances: Tolerances,
    /// Supplied-model positivity/conditioning envelope.
    pub inertia_bounds: Bounds,
    /// Triangle envelope of the nonconstant potential, Hartree.
    pub potential_envelope: Energy,
    /// `1/(2 I_mean)`, a conservative free-circle kinetic lower scale, Hartree.
    /// Used only by the tail model, never substituted for the variable operator.
    pub kinetic_lower_scale: f64,
    /// Every executed cutoff with its full quadrature and convergence evidence.
    pub history: Vec<Step>,
    /// Last full native quantization with the original potential offset restored.
    pub quantization: Quantization,
    /// Final-spectrum statistics in the requested temperature order.
    pub thermal: Vec<Thermal>,
}

impl Refinement {
    /// Require two passing intervals without treating exhaustion as convergence.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` on explicit cutoff exhaustion.
    pub fn into_converged(self) -> Result<Self> {
        if self.status == Status::ObservedConvergence {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "two stable variable-inertia cutoff/thermal intervals".into(),
                achieved: format!("{:?}", self.history.last()),
            })
        }
    }
}

/// Entire parent-funded peak, validating all scheduled native controls first.
///
/// # Errors
/// Refuses malformed schedules, baseline mismatch, invalid temperatures/tolerances
/// or any later cutoff that the fixed native quadrature controls cannot admit.
pub fn workspace_bytes(settings: Settings<'_>) -> Result<u64> {
    common::validate(settings.schedule())?;
    if settings.cutoffs.first().copied() != Some(settings.quantization.cutoff) {
        return Err(invalid(
            "variable refinement baseline cutoff differs from schedule",
        ));
    }
    let mut peak = 0;
    for &cutoff in settings.cutoffs {
        peak = peak.max(super::workspace_bytes(settings.at(cutoff))?);
    }
    OWNED_BYTES
        .checked_add(peak)
        .ok_or_else(|| invalid("variable refinement workspace overflow"))
}

/// Refine supplied variable-metric spectra and finite-level thermal statistics.
/// Both endpoint quadratures must be accepted before counting a stable interval.
/// The potential origin is excluded from comparisons and restored only at return.
///
/// # Errors
/// Native/domain/arithmetic/resource/cancellation errors return no partial result.
/// Exhaustion retains full history and the final nonconverged quantization.
pub fn run(
    ctx: &Ctx,
    inertia: Inertia<'_>,
    potential: Fourier<'_>,
    settings: Settings<'_>,
) -> Result<Refinement> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(settings)?;
    super::validate(inertia, potential, settings.quantization)?;
    let envelope = potential.coefficients.iter().try_fold(0., |sum, p| {
        finite(sum + p[0].as_hartree().hypot(p[1].as_hartree()))
    })?;
    let workspace = ctx.reserve_memory(bytes)?.child("variable_refinement");
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    let mut history = Vec::with_capacity(settings.cutoffs.len());
    let mut previous: Option<Vec<Thermal>> = None;
    let mut stable = 0;
    for (index, &cutoff) in settings.cutoffs.iter().enumerate() {
        workspace.check_cancelled()?;
        let quantization = super::run(
            &workspace.child("quadrature"),
            inertia,
            Fourier {
                offset: Energy::hartree(0.),
                coefficients: potential.coefficients,
            },
            settings.at(cutoff),
        )?;
        let thermal =
            common::statistics(&workspace, &quantization.spectrum, settings.temperatures)?;
        let mut step = record(
            &quantization,
            &thermal,
            previous.as_deref(),
            envelope,
            inertia.mean,
            settings,
        )?;
        stable = advance(history.last(), &step, settings.tolerances, stable);
        step.stable_intervals = stable;
        history.push(step);
        workspace.progress(
            Some(u64::from(cutoff)),
            None,
            Some((index + 1) as f64 / settings.cutoffs.len() as f64),
        );
        workspace.check_cancelled()?;
        if stable == 2 || index + 1 == settings.cutoffs.len() {
            return finish(
                &workspace,
                quantization,
                potential.offset,
                settings,
                history,
                envelope,
                inertia.mean,
            );
        }
        previous = Some(thermal);
    }
    Err(invalid("empty variable-inertia refinement schedule"))
}

fn record(
    q: &Quantization,
    thermal: &[Thermal],
    previous: Option<&[Thermal]>,
    envelope: f64,
    mean: f64,
    settings: Settings<'_>,
) -> Result<Step> {
    // s(theta)=integral sqrt(I) dtheta makes the intrinsic kinetic operator
    // free on a circle of length L. Cauchy–Schwarz gives L² <= (2*pi)² I_mean.
    // Min-max comparison with V >= -envelope thus permits the same Gaussian
    // tail arithmetic, now with a derived lower scale rather than a fixed I.
    let log_tail_ratio_bound = settings.temperatures.iter().zip(thermal).try_fold(
        f64::NEG_INFINITY,
        |largest, (&temperature, t)| -> Result<f64> {
            Ok(largest.max(common::tail_ratio(
                0.5 / mean,
                envelope,
                q.settings.cutoff,
                q.settings.symmetry,
                temperature,
                t.log_partition,
            )?))
        },
    )?;
    Ok(Step {
        cutoff: q.settings.cutoff,
        quadrature_status: q.status,
        grids: q.grids,
        quadrature_changes: q.changes,
        algebra: q.algebra,
        relative_ground_energy: thermal[0].ground_energy,
        eigenpair_residual: q.spectrum.residual(),
        changes: previous.map(|p| common::compare(p, thermal)).transpose()?,
        log_tail_ratio_bound,
        stable_intervals: 0,
    })
}

fn advance(previous: Option<&Step>, current: &Step, tolerances: Tolerances, stable: u8) -> u8 {
    if previous.is_some_and(|p| p.quadrature_status == super::Status::ObservedAgreement)
        && current.quadrature_status == super::Status::ObservedAgreement
        && current.changes.is_some_and(|c| c.within(tolerances))
        && current.log_tail_ratio_bound <= tolerances.tail_ratio.ln()
    {
        stable + 1
    } else {
        0
    }
}

fn finish(
    ctx: &Ctx,
    mut quantization: Quantization,
    offset: Energy,
    settings: Settings<'_>,
    history: Vec<Step>,
    envelope: f64,
    mean: f64,
) -> Result<Refinement> {
    quantization.spectrum.offset = offset.as_hartree();
    let thermal = common::statistics(ctx, &quantization.spectrum, settings.temperatures)?;
    ctx.check_cancelled()?;
    Ok(Refinement {
        status: if history.last().is_some_and(|s| s.stable_intervals == 2) {
            Status::ObservedConvergence
        } else {
            Status::CutoffExhausted
        },
        requested_cutoffs: settings.cutoffs.to_vec(),
        temperatures: settings.temperatures.to_vec(),
        tolerances: settings.tolerances,
        inertia_bounds: quantization.inertia_bounds,
        potential_envelope: Energy::hartree(envelope),
        kinetic_lower_scale: 0.5 / mean,
        history,
        quantization,
        thermal,
    })
}

#[cfg(test)]
mod tests;
