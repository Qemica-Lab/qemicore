//! Fixed-cell periodic population stability under spacing and sampling phase.
//!
//! Sixteen samples per round: eight half-step phase offsets at each of two
//! resolutions. This measured stability is not a continuum, density-bandlimit,
//! chemical-topology or physical-accuracy certificate. No cell expansion occurs.
use super::{Convention, Density, Grid, Length, Populations, Site, invalid};
use crate::field::FieldScalar;
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{basis::Basis, workspace::Reservation};

/// Versioned phase-complete, fixed-origin dyadic refinement convention.
pub const METHOD: &str = "periodic-population-spacing-eight-phases/1";
/// Versioned Bravais-lattice half-step phases and uniform fixed-cell refinement.
pub const BRAVAIS_METHOD: &str = "periodic-bravais-population-spacing-eight-phases/1";
/// Structural schedule limit, not an accuracy recommendation.
pub const MAX_ROUNDS: usize = 8;
const SAMPLES: usize = 16;

/// Explicit controls and caller-asserted integrals; no defaults imply accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Fixed geometric association radius in Bohr, not a convergence variable.
    pub radius: Length,
    /// Caller-asserted density/reference-charge interpretation.
    pub convention: Convention,
    /// Maximum site charge/spin range across the sixteen samples, in electrons.
    pub population_tolerance: f64,
    /// Maximum electron/spin integral and partition discrepancies, in electrons.
    pub count_tolerance: f64,
    /// Maximum site-volume range and volume partition discrepancy, in Bohr cubed.
    pub volume_tolerance_bohr3: f64,
    /// Explicit expected total integral; a generic basis need not be orthonormal.
    pub expected_electrons: f64,
    /// Required exactly when alpha/beta densities are supplied; alpha minus beta.
    pub expected_spin: Option<f64>,
    /// Maximum complete comparison rounds, in 1..=MAX_ROUNDS.
    pub max_rounds: usize,
    /// Consecutive complete passing rounds required for a stability verdict.
    pub consecutive_rounds: usize,
}

/// Termination distinguishes measured stability from structural/work limits.
#[derive(Debug, Clone, PartialEq)]
pub enum Stop {
    /// Required consecutive rounds passed every explicit numerical criterion.
    Converged,
    /// All requested rounds completed without the required consecutive passes.
    RoundLimit,
    /// A later complete sixteen-sample round is outside the grid domain.
    GridLimit(QError),
}

/// Compact evidence for one sample, without duplicating complete basin reports.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Actual Cartesian sample origin in Bohr.
    pub origin: [Length; 3],
    /// Ordered step lengths in Bohr (Cartesian spacing for legacy grids).
    pub spacing: [Length; 3],
    /// Actual Cartesian step vectors for Bravais geometry; absent for legacy grids.
    pub steps: Option<[[Length; 3]; 3]>,
    /// Sample dimensions; third axis fastest.
    pub counts: [usize; 3],
    /// Bit a means a half-step displacement along axis a; masks run 1..7,0.
    pub phase_mask: usize,
    /// True for the doubled-count resolution in this round.
    pub refined: bool,
    /// Site charges, retaining null on every unresolved assignment.
    pub charges: Vec<Option<f64>>,
    /// Site spin populations when supplied, retaining null assignments.
    pub spins: Option<Vec<Option<f64>>>,
    /// Associated site volumes in Bohr cubed; unresolved sites remain null.
    pub volumes_bohr3: Vec<Option<f64>>,
    /// Raw integrated electrons minus the explicitly expected value.
    pub electron_difference: f64,
    /// Raw integrated spin minus the explicitly expected value, when supplied.
    pub spin_difference: Option<f64>,
    /// Sum of basin electrons minus the direct grid integral.
    pub partition_difference: f64,
    /// Sum of basin spins minus the direct spin integral, when supplied.
    pub spin_partition_difference: Option<f64>,
    /// Sum of basin volumes minus the grid volume, in Bohr cubed.
    pub volume_difference_bohr3: f64,
    /// All raw basin populations that were not uniquely associated.
    pub unassigned_electrons: f64,
    /// Number of raw basins with no unique site, even if their mass is zero.
    pub unassigned_basins: usize,
    /// Complete number of native basins; no implicit topology matching.
    pub basins: usize,
}

/// Complete evidence for one two-resolution/eight-phase comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct Round {
    /// Coarse masks 1..7,0, then fine masks 1..7,0; last is unshifted fine.
    pub samples: [Sample; SAMPLES],
    /// Largest site-charge range; absent if any assignment is unresolved.
    pub charge_range: Option<f64>,
    /// Largest site-spin range; absent if no spin or any assignment unresolved.
    pub spin_range: Option<f64>,
    /// Largest site-volume range, in Bohr cubed; absent on unresolved assignment.
    pub volume_range_bohr3: Option<f64>,
    /// Every charge/spin/volume/count/conservation/assignment criterion passed.
    pub passed: bool,
}

/// Final full report and complete compact history, all lifetime-budgeted.
#[derive(Debug)]
pub struct Analysis<'ctx> {
    /// Controller version, separate from the native partition convention.
    pub method: &'static str,
    /// Exact requested controls; expected counts are caller assertions.
    pub settings: Settings,
    /// Measured successful or explicitly nonconverged termination.
    pub stop: Stop,
    /// Unshifted fine report from the final complete round; no basins removed.
    pub data: Populations<'ctx>,
    /// Every complete round, with no discarded failed rounds.
    pub history: Vec<Round>,
    _memory: Reservation<'ctx>,
}

struct Plan {
    // Fixed stack storage permits pricing without unadmitted heap allocation.
    rounds: [Option<[Grid; SAMPLES]>; MAX_ROUNDS],
    len: usize,
    limit: Option<QError>,
}

fn validate(s: Settings) -> Result<()> {
    if [
        s.radius.as_bohr(),
        s.population_tolerance,
        s.count_tolerance,
        s.volume_tolerance_bohr3,
        s.expected_electrons,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.)
        || s.expected_spin
            .is_some_and(|x| !x.is_finite() || x.abs() > s.expected_electrons)
        || !(1..=MAX_ROUNDS).contains(&s.max_rounds)
        || !(1..=s.max_rounds).contains(&s.consecutive_rounds)
    {
        return Err(invalid(
            "invalid periodic convergence counts, radius, tolerances or round controls",
        ));
    }
    Ok(())
}

fn refine(base: &Grid) -> Result<Grid> {
    base.refine_periodic()
}

fn phase(base: &Grid, mask: usize) -> Result<Grid> {
    base.phase_periodic(mask)
}

fn plan(grid: &Grid, settings: Settings) -> Result<Plan> {
    validate(settings)?;
    if !grid.is_periodic() {
        return Err(invalid("periodic convergence requires a periodic grid"));
    }
    let mut p = Plan {
        rounds: std::array::from_fn(|_| None),
        len: 0,
        limit: None,
    };
    let mut base = grid.clone();
    for index in 0..settings.max_rounds {
        let next = (|| -> Result<[Grid; SAMPLES]> {
            let fine = refine(&base)?;
            let mut grids = std::array::from_fn(|_| base.clone());
            for (i, g) in grids.iter_mut().enumerate() {
                *g = phase(if i < 8 { &base } else { &fine }, (i + 1) % 8)?;
            }
            Ok(grids)
        })();
        match next {
            Ok(grids) => {
                base = grids[SAMPLES - 1].clone();
                p.rounds[index] = Some(grids);
                p.len += 1;
            }
            Err(error) if p.len == 0 => return Err(error),
            Err(error) => {
                p.limit = Some(error);
                break;
            }
        }
    }
    Ok(p)
}

fn retained_bytes(sites: usize, rounds: usize) -> Result<u64> {
    if !(1..=super::super::association::MAX_SITES).contains(&sites) {
        return Err(invalid("periodic convergence requires 1..=128 sites"));
    }
    // Three site vectors per sample, complete history, one sample-array copy,
    // bounded plan/error/string overhead, MiB-rounded retained ownership.
    let bytes =
        (sites * 3 * size_of::<Option<f64>>() + size_of::<Sample>() + 128) * SAMPLES * (rounds + 1)
            + (1 << 20);
    Ok(((bytes as u64 + (1 << 20) - 1) >> 20) << 20)
}

fn planned_bytes<S: FieldScalar<Density = f64>>(
    p: &Plan,
    functions: usize,
    sites: usize,
) -> Result<u64> {
    let mut peak = 0;
    for grids in p.rounds.iter().flatten() {
        peak = peak.max(super::workspace_bytes::<S>(
            &grids[SAMPLES - 1],
            functions,
            sites,
        )?);
    }
    peak.checked_add(retained_bytes(sites, p.len)?)
        .ok_or_else(|| invalid("periodic convergence workspace overflow"))
}

/// Conservative peak for the complete structurally admissible schedule prefix.
/// History and final native result remain charged until drop. Caller matrices,
/// basis ownership and provider-internal scratch are additional. Memory limits
/// never select a weaker schedule or change requested tolerances.
///
/// # Errors
/// Refuses malformed controls, a nonperiodic or inadmissible initial grid,
/// invalid site/function counts and arithmetic overflow. Later grid limits
/// are reported as explicit nonconverged stops by [`run`].
pub fn workspace_bytes<S: FieldScalar<Density = f64>>(
    grid: &Grid,
    functions: usize,
    sites: usize,
    settings: Settings,
) -> Result<u64> {
    planned_bytes::<S>(&plan(grid, settings)?, functions, sites)
}

/// Compare periodic site populations across spacing and all half-step phases.
/// Integrals and expected counts are not inferred from a basis or matrix trace.
/// The final full report is the unshifted fine grid of the final complete round.
///
/// # Errors
/// Refuses malformed input, spin/count-policy mismatch, inadmissible first
/// round, insufficient complete-peak memory, numerical/provider failures and
/// cancellation. Such errors return no partial analysis or shortened history.
pub fn run<'ctx, B: Basis + ?Sized>(
    ctx: &'ctx Ctx,
    basis: &B,
    density: Density<'_, B::Value>,
    grid: &Grid,
    sites: &[Site],
    settings: Settings,
) -> Result<Analysis<'ctx>>
where
    B::Value: FieldScalar<Density = f64>,
{
    ctx.check_cancelled()?;
    let p = plan(grid, settings)?;
    if matches!(density, Density::Collinear { .. }) != settings.expected_spin.is_some() {
        return Err(invalid(
            "expected spin must be supplied exactly for collinear density",
        ));
    }
    ctx.memory().check(planned_bytes::<B::Value>(
        &p,
        basis.dimension(),
        sites.len(),
    )?)?;
    let memory = Reservation::new(ctx, retained_bytes(sites.len(), p.len)?)?;
    let mut history = Vec::with_capacity(p.len);
    let mut streak = 0;
    for (index, grids) in p.rounds.iter().flatten().enumerate() {
        ctx.check_cancelled()?;
        let (round, data) = evaluate(ctx, basis, density, sites, settings, grids)?;
        streak = if round.passed { streak + 1 } else { 0 };
        history.push(round);
        ctx.child("periodic_convergence_round")
            .progress(Some((index + 1) as u64), None, None);
        ctx.check_cancelled()?;
        if streak >= settings.consecutive_rounds || index + 1 == p.len {
            let stop = if streak >= settings.consecutive_rounds {
                Stop::Converged
            } else {
                p.limit.clone().map_or(Stop::RoundLimit, Stop::GridLimit)
            };
            ctx.child("periodic_convergence_publish")
                .progress(None, None, Some(1.));
            ctx.check_cancelled()?;
            return Ok(Analysis {
                method: if grid.is_bravais() {
                    BRAVAIS_METHOD
                } else {
                    METHOD
                },
                settings,
                stop,
                data,
                history,
                _memory: memory,
            });
        }
    }
    Err(invalid("periodic convergence needs a complete round"))
}

fn evaluate<'ctx, B: Basis + ?Sized>(
    ctx: &'ctx Ctx,
    basis: &B,
    density: Density<'_, B::Value>,
    sites: &[Site],
    settings: Settings,
    grids: &[Grid; SAMPLES],
) -> Result<(Round, Populations<'ctx>)>
where
    B::Value: FieldScalar<Density = f64>,
{
    let mut samples = Vec::with_capacity(SAMPLES);
    for (index, grid) in grids.iter().enumerate() {
        let data = super::run(
            ctx,
            basis,
            density,
            grid,
            sites,
            settings.radius,
            settings.convention,
        )?;
        samples.push(sample(&data, settings, index)?);
        ctx.child("periodic_convergence_sample")
            .progress(Some((index + 1) as u64), None, None);
        ctx.check_cancelled()?;
        if index + 1 == SAMPLES {
            let samples = samples
                .try_into()
                .map_err(|_| invalid("incomplete periodic comparison"))?;
            return Ok((assess(samples, settings), data));
        }
    }
    Err(invalid("incomplete periodic comparison"))
}

fn sample(data: &Populations<'_>, settings: Settings, index: usize) -> Result<Sample> {
    Ok(Sample {
        origin: data.grid.point(0).expect("valid grid"),
        spacing: data.grid.spacing(),
        steps: data
            .grid
            .is_bravais()
            .then(|| data.grid.steps_bohr().map(|v| v.map(Length::bohr))),
        counts: data.grid.counts(),
        phase_mask: (index + 1) % 8,
        refined: index >= 8,
        charges: data.charges.clone(),
        spins: data.spins.clone(),
        volumes_bohr3: data
            .association
            .site_basins
            .iter()
            .map(|i| i.map(|i| data.basins[i].volume_bohr3))
            .collect(),
        electron_difference: super::finite(data.electrons - settings.expected_electrons)?,
        spin_difference: data
            .spin
            .zip(settings.expected_spin)
            .map(|(x, y)| super::finite(x - y))
            .transpose()?,
        partition_difference: data.partition_difference,
        spin_partition_difference: data.spin_partition_difference,
        volume_difference_bohr3: data.volume_difference_bohr3,
        unassigned_electrons: data.unassigned_electrons,
        unassigned_basins: data
            .association
            .basins
            .iter()
            .filter(|b| b.site.is_none())
            .count(),
        basins: data.basins.len(),
    })
}

fn range(values: [&[Option<f64>]; SAMPLES]) -> Option<f64> {
    let n = values[0].len();
    if n == 0 || values.iter().any(|v| v.len() != n) {
        return None;
    }
    let mut maximum = 0.0_f64;
    for i in 0..n {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for v in values {
            let x = v[i]?;
            if !x.is_finite() {
                return None;
            }
            lo = lo.min(x);
            hi = hi.max(x);
        }
        let difference = hi - lo;
        if !difference.is_finite() {
            return None;
        }
        maximum = maximum.max(difference);
    }
    Some(maximum)
}

fn assess(samples: [Sample; SAMPLES], settings: Settings) -> Round {
    let charge_range = range(samples.each_ref().map(|s| s.charges.as_slice()));
    let spin_range = settings.expected_spin.and_then(|_| {
        let values = samples.each_ref().map(|s| s.spins.as_deref());
        if values.iter().any(Option::is_none) {
            return None;
        }
        range(values.map(|v| v.expect("checked spin")))
    });
    let volume_range_bohr3 = range(samples.each_ref().map(|s| s.volumes_bohr3.as_slice()));
    let small = |x: f64, tolerance: f64| x.is_finite() && x.abs() <= tolerance;
    let count = |x| small(x, settings.count_tolerance);
    let passed = charge_range.is_some_and(|x| small(x, settings.population_tolerance))
        && (settings.expected_spin.is_none()
            || spin_range.is_some_and(|x| small(x, settings.population_tolerance)))
        && volume_range_bohr3.is_some_and(|x| small(x, settings.volume_tolerance_bohr3))
        && samples.iter().all(|s| {
            s.unassigned_basins == 0
                && count(s.unassigned_electrons)
                && count(s.electron_difference)
                && count(s.partition_difference)
                && small(s.volume_difference_bohr3, settings.volume_tolerance_bohr3)
                && if settings.expected_spin.is_some() {
                    s.spin_difference.is_some_and(count)
                        && s.spin_partition_difference.is_some_and(count)
                } else {
                    s.spin_difference.is_none() && s.spin_partition_difference.is_none()
                }
        });
    Round {
        samples,
        charge_range,
        spin_range,
        volume_range_bohr3,
        passed,
    }
}
