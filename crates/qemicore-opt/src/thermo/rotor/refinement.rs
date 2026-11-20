//! Scheduled Fourier-cutoff refinement of supplied native rotor models.
//!
//! Success means two consecutive observable comparisons and the omitted-index
//! partition-tail guard passed. It is not a rigorous total-error certificate:
//! the tail model does not bound errors in retained Ritz levels or thermal
//! moments, and binary64 bounds are not outward-rounded enclosures.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::workspace::Reservation;

use super::{BOLTZMANN_HARTREE_PER_KELVIN, Fourier, Spectrum, Thermal, finite, invalid};

/// Maximum number of explicitly scheduled cutoff solves.
pub const MAX_STEPS: usize = 16;
/// Maximum number of temperatures tested at every refinement.
pub const MAX_TEMPERATURES: usize = 32;

/// Explicit absolute tolerances; no empirical physical defaults are inferred.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    /// Ground, mean and Helmholtz energy change limits, in Hartree.
    pub energy: f64,
    /// Entropy change limit, in Hartree/K.
    pub entropy: f64,
    /// Heat-capacity change limit, in Hartree/K.
    pub heat_capacity: f64,
    /// Dimensionless log-partition change limit.
    pub log_partition: f64,
    /// Upper limit on the modeled omitted/retained partition ratio, in (0, 1].
    pub tail_ratio: f64,
}

/// Caller-selected refinement domain. Both arrays must strictly increase.
#[derive(Debug, Clone, Copy)]
pub struct Settings<'a> {
    /// Three to sixteen cutoffs in 1..=128; all must contain active harmonics.
    pub cutoffs: &'a [u32],
    /// One to thirty-two finite positive temperatures in Kelvin.
    pub temperatures: &'a [f64],
    /// Positive finite tolerances tested at every temperature.
    pub tolerances: Tolerances,
}

/// Absolute changes between adjacent scheduled cutoffs, maximized over T.
/// Energy and log-partition comparisons remove the common potential offset.
#[derive(Debug, Clone, Copy, Default)]
pub struct Changes {
    /// Ground-energy change, Hartree.
    pub ground_energy: f64,
    /// Maximum mean-energy change, Hartree.
    pub energy: f64,
    /// Maximum Helmholtz-energy change, Hartree.
    pub helmholtz: f64,
    /// Maximum entropy change, Hartree/K.
    pub entropy: f64,
    /// Maximum heat-capacity change, Hartree/K.
    pub heat_capacity: f64,
    /// Maximum dimensionless log-partition change.
    pub log_partition: f64,
}

impl Changes {
    pub(super) fn within(self, t: Tolerances) -> bool {
        self.ground_energy <= t.energy
            && self.energy <= t.energy
            && self.helmholtz <= t.energy
            && self.entropy <= t.entropy
            && self.heat_capacity <= t.heat_capacity
            && self.log_partition <= t.log_partition
    }
}

/// One executed cutoff and its convergence evidence.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// Maximum absolute Fourier wave number used.
    pub cutoff: u32,
    /// Ground energy excluding the caller's constant offset, Hartree.
    pub relative_ground_energy: f64,
    /// Algebraic residual within this finite matrix, Hartree.
    pub eigenpair_residual: f64,
    /// None at the first cutoff; otherwise maxima versus the preceding cutoff.
    pub changes: Option<Changes>,
    /// Largest log of the modeled omitted/retained partition ratio over T.
    /// This tail estimate excludes retained-level and floating-point errors.
    pub log_tail_ratio_bound: f64,
    /// Consecutive intervals passing every observable and tail criterion.
    pub stable_intervals: u8,
}

/// A finite requested schedule either passes or exhausts its cutoffs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Two consecutive refinements passed; not a physical/error certificate.
    ObservedConvergence,
    /// Last requested cutoff was reached without the required evidence.
    CutoffExhausted,
}

/// Native refinement result, including explicit nonconvergence diagnostics.
/// Returned storage becomes caller-owned after the call.
#[derive(Debug)]
pub struct Refinement {
    /// Observed convergence or explicit schedule exhaustion.
    pub status: Status,
    /// Full requested schedule, including any unexecuted larger cutoffs.
    pub requested_cutoffs: Vec<u32>,
    /// Requested temperatures, in increasing order, Kelvin.
    pub temperatures: Vec<f64>,
    /// Exact requested tolerances.
    pub tolerances: Tolerances,
    /// Every executed cutoff, including the initial comparison baseline.
    pub history: Vec<Step>,
    /// Spectrum at the last executed cutoff, retaining the supplied offset.
    pub spectrum: Spectrum,
    /// Statistics of that spectrum, in the requested temperature order.
    pub thermal: Vec<Thermal>,
}

impl Refinement {
    /// Consume only a result with the required observed-convergence evidence.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` for an exhausted schedule; it never silently
    /// substitutes the last finite spectrum for a converged result.
    pub fn into_converged(self) -> Result<Self> {
        if self.status == Status::ObservedConvergence {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "two consecutive rotor refinements meeting every requested tolerance"
                    .into(),
                achieved: format!(
                    "cutoff {} exhausted after {} solves",
                    self.spectrum.cutoff(),
                    self.history.len()
                ),
            })
        }
    }
}

/// Maximum scheduled native solve plus owned history/statistics/level storage.
/// Inputs and returned storage after the call are caller-owned.
///
/// # Errors
/// Refuses malformed schedules, temperatures and tolerances.
pub fn workspace_bytes(settings: Settings<'_>) -> Result<u64> {
    validate(settings)?;
    let last = settings
        .cutoffs
        .last()
        .copied()
        .ok_or_else(|| invalid("empty cutoff schedule"))?;
    Ok(owned_bytes(settings) + super::workspace_bytes(last)?)
}

fn owned_bytes(settings: Settings<'_>) -> u64 {
    // Bounds are validated first. Cover two overlapping maximum spectra and
    // three temperature arrays, besides the copied controls and step records.
    let bytes = 4096
        + 2 * 257 * size_of::<f64>()
        + settings.cutoffs.len() * (size_of::<u32>() + size_of::<Step>())
        + settings.temperatures.len() * (size_of::<f64>() + 3 * size_of::<Thermal>());
    ((bytes as u64 + (1 << 20) - 1) >> 20) << 20
}

pub(super) fn validate(settings: Settings<'_>) -> Result<()> {
    if !(3..=MAX_STEPS).contains(&settings.cutoffs.len())
        || !(1..=MAX_TEMPERATURES).contains(&settings.temperatures.len())
        || settings
            .cutoffs
            .iter()
            .any(|k| !(1..=super::MAX_CUTOFF).contains(k))
        || settings.cutoffs.windows(2).any(|p| p[0] >= p[1])
        || settings.temperatures.windows(2).any(|p| p[0] >= p[1])
        || settings
            .temperatures
            .iter()
            .any(|t| !t.is_finite() || *t <= 0. || BOLTZMANN_HARTREE_PER_KELVIN * t <= 0.)
    {
        return Err(invalid(
            "refinement needs 3..=16 increasing cutoffs and 1..=32 increasing positive temperatures",
        ));
    }
    let t = settings.tolerances;
    if [
        t.energy,
        t.entropy,
        t.heat_capacity,
        t.log_partition,
        t.tail_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v <= 0.)
        || t.tail_ratio > 1.
    {
        return Err(invalid(
            "refinement tolerances must be positive finite, with tail_ratio <= 1",
        ));
    }
    Ok(())
}

/// Refine supplied spectra until two consecutive all-temperature checks pass.
/// Constant offsets are excluded from comparisons, then restored in outputs.
/// Nonconvergence is explicit in [`Refinement::status`]; use
/// [`Refinement::into_converged`] when exhaustion must be an error.
///
/// # Errors
/// Refuses invalid native models/controls, insufficient memory, cancellation
/// and unrepresentable arithmetic. No partial result is returned on errors.
pub fn run(
    ctx: &Ctx,
    inertia: f64,
    potential: Fourier<'_>,
    symmetry: u32,
    settings: Settings<'_>,
) -> Result<Refinement> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(settings)?;
    let kinetic = super::validate(inertia, potential, settings.cutoffs[0], symmetry)?;
    let envelope = potential.coefficients.iter().try_fold(0., |sum, p| {
        finite(sum + p[0].as_hartree().hypot(p[1].as_hartree()))
    })?;
    ctx.memory().check(bytes)?;
    let _owner = Reservation::new(ctx, owned_bytes(settings))?;
    let mut history = Vec::with_capacity(settings.cutoffs.len());
    let mut previous: Option<Vec<Thermal>> = None;
    let mut stable_intervals = 0;
    for (index, &cutoff) in settings.cutoffs.iter().enumerate() {
        ctx.check_cancelled()?;
        let spectrum = super::run(
            ctx,
            inertia,
            Fourier {
                offset: Energy::hartree(0.),
                coefficients: potential.coefficients,
            },
            cutoff,
            symmetry,
        )?;
        let thermal = statistics(ctx, &spectrum, settings.temperatures)?;
        let changes = previous
            .as_ref()
            .map(|p| compare(p, &thermal))
            .transpose()?;
        let log_tail_ratio_bound = settings.temperatures.iter().zip(&thermal).try_fold(
            f64::NEG_INFINITY,
            |maximum, (&temperature, t)| {
                Ok::<_, QError>(maximum.max(tail_ratio(
                    kinetic,
                    envelope,
                    cutoff,
                    symmetry,
                    temperature,
                    t.log_partition,
                )?))
            },
        )?;
        let passed = changes.is_some_and(|c| c.within(settings.tolerances))
            && log_tail_ratio_bound <= settings.tolerances.tail_ratio.ln();
        stable_intervals = if passed { stable_intervals + 1 } else { 0 };
        history.push(Step {
            cutoff,
            relative_ground_energy: thermal[0].ground_energy,
            eigenpair_residual: spectrum.residual(),
            changes,
            log_tail_ratio_bound,
            stable_intervals,
        });
        if stable_intervals == 2 || index + 1 == settings.cutoffs.len() {
            return finish(
                ctx,
                spectrum,
                potential.offset,
                settings,
                history,
                stable_intervals == 2,
            );
        }
        previous = Some(thermal);
    }
    Err(invalid("empty refinement schedule"))
}

pub(super) fn statistics(
    ctx: &Ctx,
    spectrum: &Spectrum,
    temperatures: &[f64],
) -> Result<Vec<Thermal>> {
    temperatures
        .iter()
        .map(|&t| spectrum.thermal(ctx, t))
        .collect()
}

pub(super) fn compare(previous: &[Thermal], current: &[Thermal]) -> Result<Changes> {
    let mut changes = Changes::default();
    for (p, c) in previous.iter().zip(current) {
        for (output, before, after) in [
            (&mut changes.ground_energy, p.ground_energy, c.ground_energy),
            (&mut changes.energy, p.energy, c.energy),
            (&mut changes.helmholtz, p.helmholtz, c.helmholtz),
            (&mut changes.entropy, p.entropy, c.entropy),
            (&mut changes.heat_capacity, p.heat_capacity, c.heat_capacity),
            (&mut changes.log_partition, p.log_partition, c.log_partition),
        ] {
            *output = output.max(finite(after - before)?.abs());
        }
    }
    Ok(changes)
}

pub(super) fn tail_ratio(
    kinetic: f64,
    envelope: f64,
    cutoff: u32,
    symmetry: u32,
    temperature: f64,
    log_q: f64,
) -> Result<f64> {
    // Min-max ordering: omitted exact eigenvalues lie above paired free-circle
    // states m >= K+1 minus the potential envelope. Bound their Gaussian sum
    // geometrically and divide by the retained Ritz partition sum. This is
    // an analytic-model diagnostic, not an outward-rounded numerical enclosure.
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * temperature;
    let n = f64::from(cutoff + 1);
    let first = finite(envelope - finite(kinetic * n * n)?)? / kt;
    let gap = finite(kinetic * (2. * n + 1.) / kt)?;
    if gap <= 0. {
        return Err(super::numeric());
    }
    let log_denominator = (-(-gap).exp_m1()).ln();
    finite(std::f64::consts::LN_2 + first - log_denominator - log_q - f64::from(symmetry).ln())
}

fn finish(
    ctx: &Ctx,
    mut spectrum: Spectrum,
    offset: Energy,
    settings: Settings<'_>,
    history: Vec<Step>,
    converged: bool,
) -> Result<Refinement> {
    spectrum.offset = offset.as_hartree();
    let thermal = statistics(ctx, &spectrum, settings.temperatures)?;
    ctx.check_cancelled()?;
    Ok(Refinement {
        status: if converged {
            Status::ObservedConvergence
        } else {
            Status::CutoffExhausted
        },
        requested_cutoffs: settings.cutoffs.to_vec(),
        temperatures: settings.temperatures.to_vec(),
        tolerances: settings.tolerances,
        history,
        spectrum,
        thermal,
    })
}

#[cfg(test)]
mod tests;
