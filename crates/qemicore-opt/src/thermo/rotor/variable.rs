//! Intrinsic one-dimensional Laplace–Beltrami rotor with supplied inertia.
//!
//! Uses the measure sqrt(I) dtheta, not a flat-measure inverse-inertia operator.
//! Quadrature agreement is distinct from angular-basis convergence and physical
//! accuracy. No full rovibrational Hamiltonian or geometric potential is inferred.

use super::{Energy, Fourier, Spectrum, finite, invalid};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

mod algebra;
pub mod refinement;

/// Maximum initial quadrature size; the last grid has at most 16383 points.
pub const MAX_POINTS: usize = 4095;
/// Full peak, including overlapping matrices, whitening and eigensolver copies.
/// Sixteen 257-square binary64 matrices need less than nine MiB; the remainder
/// covers eigensolver temporaries, projections, vectors and retained records.
const OWNED_BYTES: u64 = 16 << 20;
pub(super) const MIN_ENVELOPE_RATIO: f64 = 1e-8;

/// `mean + sum_n (a_n cos(n theta) + b_n sin(n theta))`, electron-mass Bohr².
#[derive(Debug, Clone, Copy)]
pub struct Inertia<'a> {
    /// Positive Fourier constant, not an adopted constant-inertia approximation.
    pub mean: f64,
    /// At most 64 finite cosine/sine pairs, starting at harmonic one.
    pub coefficients: &'a [[f64; 2]],
}

/// Explicit finite-basis and quadrature controls; no defaults are inferred.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Maximum angular Fourier wave number, 1..=128.
    pub cutoff: u32,
    /// Conventional counting divisor, 1..=64; must divide all active harmonics.
    pub symmetry: u32,
    /// Odd first grid in 5..=4095, greater than `2*cutoff + 64`.
    /// The next grids are `2*N+1` and `4*N+3`, at the same cutoff.
    pub points: usize,
    /// Positive absolute tolerance for each Hamiltonian entry and level, Hartree.
    pub energy_tolerance: Energy,
    /// Positive dimensionless entrywise weighted-overlap tolerance, at most one.
    pub overlap_tolerance: f64,
}

/// Conservative Fourier triangle envelopes, not outward-rounded bounds.
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    /// Lower inertia envelope, electron-mass Bohr².
    pub lower: f64,
    /// Upper inertia envelope, electron-mass Bohr².
    pub upper: f64,
}

/// Evidence within one discretized generalized eigenproblem.
#[derive(Debug, Clone, Copy)]
pub struct Algebra {
    /// Largest `H C - S C E` component divided by max|H| and that column's
    /// max|C|, with the potential offset excluded. Limit: 1e-9.
    pub generalized_residual: f64,
    /// Largest component of `C^T S C - identity`. Limit: 1e-9.
    pub normalization_error: f64,
    /// Largest/smallest eigenvalue of the weighted overlap.
    pub overlap_condition: f64,
}

/// Differences between adjacent quadrature grids at fixed angular cutoff.
#[derive(Debug, Clone, Copy)]
pub struct Changes {
    /// Largest absolute weighted-overlap entry difference.
    pub overlap: f64,
    /// Largest absolute Hamiltonian entry difference, Hartree, offset excluded.
    pub hamiltonian: Energy,
    /// Largest absolute difference over every retained level, Hartree.
    pub levels: Energy,
}

impl Changes {
    fn passes(self, settings: Settings) -> bool {
        self.overlap <= settings.overlap_tolerance
            && self.hamiltonian.as_hartree() <= settings.energy_tolerance.as_hartree()
            && self.levels.as_hartree() <= settings.energy_tolerance.as_hartree()
    }
}

/// Quadrature outcome only; angular-basis and thermal tails are not checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Both quadrature intervals pass every matrix and level comparison.
    ObservedAgreement,
    /// At least one interval fails; the final spectrum is not accepted.
    QuadratureMismatch,
}

/// Three-grid result; returned arrays become caller-owned on return.
#[derive(Debug)]
pub struct Quantization {
    /// Explicit agreement or mismatch, not a continuum accuracy certificate.
    pub status: Status,
    /// Exact requested controls.
    pub settings: Settings,
    /// Conservative supplied-model positivity evidence.
    pub inertia_bounds: Bounds,
    /// All three evaluated grid sizes.
    pub grids: [usize; 3],
    /// First-to-second and second-to-third discrepancies.
    pub changes: [Changes; 2],
    /// Generalized residual, normalization and conditioning for each grid.
    pub algebra: [Algebra; 3],
    /// Last spectrum, even on mismatch; finite-level thermal statistics only.
    pub spectrum: Spectrum,
}

impl Quantization {
    /// Require both quadrature comparisons, without claiming cutoff convergence.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` on quadrature mismatch.
    pub fn into_accepted(self) -> Result<Self> {
        if self.status == Status::ObservedAgreement {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "two stable variable-inertia quadrature intervals".into(),
                achieved: format!("{:?}", self.changes),
            })
        }
    }
}

/// Complete fixed peak for the bounded native domain.
///
/// # Errors
/// Refuses invalid cutoff, symmetry, grid size or tolerances.
pub fn workspace_bytes(settings: Settings) -> Result<u64> {
    super::workspace_bytes(settings.cutoff)?;
    if !(1..=64).contains(&settings.symmetry)
        || !(5..=MAX_POINTS).contains(&settings.points)
        || settings.points.is_multiple_of(2)
        || settings.points <= 2 * settings.cutoff as usize + super::MAX_HARMONICS
        || !settings.energy_tolerance.as_hartree().is_finite()
        || settings.energy_tolerance.as_hartree() <= 0.
        || !settings.overlap_tolerance.is_finite()
        || settings.overlap_tolerance <= 0.
        || settings.overlap_tolerance > 1.
    {
        return Err(invalid(
            "invalid variable-inertia grid, symmetry or tolerances",
        ));
    }
    Ok(OWNED_BYTES)
}

/// Quantize `-1/(2 sqrt(I)) d [1/sqrt(I) d] + V` on the periodic circle.
/// Fourier amplitudes define the full supplied model; no inertia is averaged.
/// A conservative envelope ratio above 1e-8 is required for numerical admission.
///
/// # Errors
/// Invalid/ill-conditioned models, arithmetic, eigensolver, memory or cancellation
/// failures return no partial result. Quadrature mismatch retains explicit status.
pub fn run(
    ctx: &Ctx,
    inertia: Inertia<'_>,
    potential: Fourier<'_>,
    settings: Settings,
) -> Result<Quantization> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(settings)?;
    let inertia_bounds = validate(inertia, potential, settings)?;
    let workspace = ctx.reserve_memory(bytes)?;
    let _owner = Reservation::new(&workspace, bytes)?;
    let grids = [
        settings.points,
        2 * settings.points + 1,
        4 * settings.points + 3,
    ];
    let mut previous = algebra::compute(&workspace, inertia, potential, settings, grids[0])?;
    let first = previous.algebra;
    let mut records = Vec::with_capacity(2);
    for (index, &points) in grids[1..].iter().enumerate() {
        let next = algebra::compute(&workspace, inertia, potential, settings, points)?;
        records.push((compare(&previous, &next)?, next.algebra));
        previous = next;
        workspace.progress(
            Some((index + 1) as u64),
            None,
            Some((index + 1) as f64 / 2.),
        );
        workspace.check_cancelled()?;
    }
    let changes = [records[0].0, records[1].0];
    Ok(Quantization {
        status: if changes.iter().all(|c| c.passes(settings)) {
            Status::ObservedAgreement
        } else {
            Status::QuadratureMismatch
        },
        settings,
        inertia_bounds,
        grids,
        changes,
        algebra: [first, records[0].1, records[1].1],
        spectrum: previous.spectrum,
    })
}

fn validate(inertia: Inertia<'_>, potential: Fourier<'_>, settings: Settings) -> Result<Bounds> {
    super::validate_model(inertia.mean, potential, settings.cutoff, settings.symmetry)?;
    if inertia.coefficients.len() > super::MAX_HARMONICS {
        return Err(invalid("at most 64 inertia harmonics"));
    }
    let mut radius = 0.;
    for (index, &[a, b]) in inertia.coefficients.iter().enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid("nonfinite inertia coefficient"));
        }
        if (a != 0. || b != 0.)
            && (index + 1 > settings.cutoff as usize
                || !(index + 1).is_multiple_of(settings.symmetry as usize))
        {
            return Err(invalid(
                "inertia harmonic exceeds cutoff or violates symmetry",
            ));
        }
        radius = finite(radius + a.hypot(b))?;
    }
    let lower = finite(inertia.mean - radius)?;
    let upper = finite(inertia.mean + radius)?;
    if lower <= 0. || lower / upper <= MIN_ENVELOPE_RATIO {
        return Err(invalid(
            "inertia positivity/conditioning envelope is unresolved",
        ));
    }
    Ok(Bounds { lower, upper })
}

fn difference(a: &Matrix<f64>, b: &Matrix<f64>) -> Result<f64> {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .try_fold(0_f64, |largest, (a, b)| {
            Ok(largest.max(finite(a - b)?.abs()))
        })
}

fn compare(a: &algebra::Grid, b: &algebra::Grid) -> Result<Changes> {
    let levels = a
        .spectrum
        .levels
        .iter()
        .zip(&b.spectrum.levels)
        .try_fold(0_f64, |largest, (a, b)| -> Result<f64> {
            Ok(largest.max(finite(a - b)?.abs()))
        })?;
    Ok(Changes {
        overlap: difference(&a.overlap, &b.overlap)?,
        hamiltonian: Energy::hartree(difference(&a.hamiltonian, &b.hamiltonian)?),
        levels: Energy::hartree(levels),
    })
}

#[cfg(test)]
mod tests;
