//! Infrared spectra from the dipole time series of a molecular-dynamics run,
//! and their comparison with harmonic or VPT2 band positions.
//!
//! # Why an MD spectrum belongs next to VPT2
//!
//! VPT2 and VCI are the accurate route to gas-phase fundamentals of a
//! semi-rigid molecule, but both expand the potential about one minimum and
//! both decide resonances by thresholds. A classical trajectory on the same
//! surface makes neither choice: it samples the anharmonic potential as it
//! is, at a temperature, with every coupling. It is therefore an
//! *independent* check on the same electronic structure. Where the two agree
//! the band is well described; where they disagree by more than the MD
//! statistical error, the gap is a measured model-form error of one of them
//! — and classical MD is biased in a known direction (no zero-point energy,
//! so X–H stretches come out too blue and soft modes too classical), which
//! is why the gap is reported as a signed term rather than folded in.
//!
//! # The spectrum
//!
//! The classical absorption line shape is the Fourier transform of the
//! autocorrelation of the dipole moment's time derivative (equivalently `ω²`
//! times that of the dipole), [`run`]:
//!
//! ```text
//! I(ω) ∝ ∫ ⟨μ̇(0)·μ̇(t)⟩ w(t) cos(ωt) dt
//! ```
//!
//! `μ̇` is a central difference of the recorded dipoles (one per MD step),
//! whose transfer function `(sin ωΔt/ωΔt)²` is divided out of the line
//! shape below half the Nyquist limit (it would otherwise lower a 4000 cm⁻¹
//! band by 5% at a 0.5 fs step), the autocorrelation is the unbiased estimate `1/(N−τ) Σ μ̇_n·μ̇_{n+τ}`
//! evaluated by FFT, truncated at a maximum lag `L` and tapered by a window
//! `w` (Hann by default) so the transform has no truncation ripple, and the
//! cosine transform is zero-padded so peaks can be located between the
//! natural frequency spacing `1/(L Δt)`.
//!
//! # The harmonic quantum correction is this line shape
//!
//! Ramírez, López-Ciudad, Kumar and Marx (J. Chem. Phys. 121, 3973 (2004))
//! write the absorption as `ω(1 − e^{−βħω}) Q(ω) I_cl(ω)`, with `I_cl` the
//! transform of the classical *dipole* autocorrelation and `Q` the quantum
//! correction, and find the harmonic one, `Q = βħω/(1 − e^{−βħω})`, best
//! among the simple corrections and the only one consistent with the
//! fluctuation–dissipation theorem. The product is `βħ ω² I_cl(ω)`: the
//! prefactor's `1 − e^{−βħω}` cancels the correction's, and what is left is
//! `ω²` times the dipole spectrum — the transform of the dipole-derivative
//! autocorrelation above, which is also the absorption of a classical dipole
//! in a classical field. So [`QuantumCorrection::Harmonic`] and
//! [`QuantumCorrection::None`] name one line shape from its two derivations
//! and return the same numbers; neither multiplies anything. Until
//! 2026-11-30 `Harmonic` multiplied this line shape by `Q` a second time,
//! which over-weighted a 3500 cm⁻¹ band about seventeen-fold at 300 K against
//! a low one. The form with the quantum prefactor and no correction
//! (`Q = 1`, `ω(1 − e^{−βħω}) I_cl`) is not offered. No factor moves a
//! classical band toward a quantum one.
//!
//! Peaks are local maxima above a fraction of the strongest, located by a
//! three-point parabola (on the logarithm where positive), with the FWHM
//! from linear interpolation. With [`Settings::blocks`] ≥ 2 the series is
//! also cut into consecutive blocks, each block's spectrum is analysed the
//! same way, and the standard error of the matched peak positions is the
//! band's statistical uncertainty — the house principle that every number
//! carries its error.
//!
//! # Recording dipoles without touching the integrator
//!
//! [`run_with_dipoles`] runs the existing [`super::run_from`] with a
//! wrapping gradient source that keeps the dipole each evaluation returns.
//! MD evaluates its source exactly once per step (`steps + 1` times), so the
//! series has one dipole per step at the MD time step, finer than the frame
//! stride. The integrator, its ensembles and its trajectories are unchanged.
//!
//! # Limits
//!
//! Classical nuclei; no path-integral or centroid correction. The spectrum
//! is in arbitrary units (normalized to its maximum): positions and widths
//! are the product, not absolute absorption. Periodic cells are refused,
//! since a wrapped cell's dipole is not a continuous function of time. The
//! Nyquist limit `1/(2Δt)` and the resolution `1/(LΔt)` are reported; a
//! band above the first or narrower than the second is not resolved.

use std::cell::RefCell;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::units::WAVENUMBERS_PER_HARTREE;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::fft::{Direction, Plan};
use qemicore_tensor::workspace::Reservation;

use super::{Evaluation, Lattice, Settings as MdSettings, Trajectory};

/// Speed of light in cm/s, exact.
const CM_PER_SECOND: f64 = 2.997_924_58e10;

/// Fewest dipoles a spectrum is computed from.
pub const MIN_SAMPLES: usize = 16;

/// Positions in, energy, gradient and dipole out.
///
/// Implemented for every `Fn(&Ctx, &Molecule) -> Result<(Evaluation, [f64; 3])>`.
pub trait DipoleSource {
    /// Evaluate the surface and the dipole (e·bohr) at `structure`.
    ///
    /// # Errors
    /// Whatever the underlying method raises.
    fn evaluate(&self, ctx: &Ctx, structure: &Molecule) -> Result<(Evaluation, [f64; 3])>;
}

impl<F> DipoleSource for F
where
    F: Fn(&Ctx, &Molecule) -> Result<(Evaluation, [f64; 3])>,
{
    fn evaluate(&self, ctx: &Ctx, structure: &Molecule) -> Result<(Evaluation, [f64; 3])> {
        self(ctx, structure)
    }
}

/// A dipole time series at a uniform step.
#[derive(Debug, Clone, PartialEq)]
pub struct DipoleSeries {
    /// Time between samples, fs.
    pub dt_fs: f64,
    /// Dipole moments, e·bohr, one per sample.
    pub dipoles: Vec<[f64; 3]>,
    /// Temperature the trajectory was run at, K (used by the quantum
    /// correction).
    pub temperature_k: f64,
}

/// Run molecular dynamics and record the dipole of every evaluation.
///
/// # Errors
/// As [`super::run_from`]; refuses a periodic cell and reports an internal
/// error if the recorded count does not match the evaluations.
pub fn run_with_dipoles<S>(
    ctx: &Ctx,
    structure: &Molecule,
    velocities: Option<&[[f64; 3]]>,
    cell: Option<&Lattice>,
    settings: &MdSettings,
    source: &S,
) -> Result<(Trajectory, DipoleSeries)>
where
    S: DipoleSource + ?Sized,
{
    if cell.is_some() {
        return Err(invalid(
            "cell",
            "a periodic cell's dipole is not continuous in time; record an isolated system",
        ));
    }
    settings.validate()?;
    let bytes = u64::try_from(settings.steps.saturating_add(1))
        .ok()
        .and_then(|n| n.checked_mul(24))
        .ok_or_else(|| invalid("steps", "dipole storage overflow"))?;
    let _memory = Reservation::new(ctx, bytes)?;
    let recorded = RefCell::new(Vec::with_capacity(settings.steps + 1));
    let wrapped = |ctx: &Ctx, structure: &Molecule| -> Result<Evaluation> {
        let (evaluation, dipole) = source.evaluate(ctx, structure)?;
        if dipole.iter().any(|x| !x.is_finite()) {
            return Err(QError::Numeric {
                operation: "md.dipole".into(),
                message: "non-finite dipole".into(),
            });
        }
        recorded.borrow_mut().push(dipole);
        Ok(evaluation)
    };
    let trajectory = super::run_from(ctx, structure, velocities, None, settings, &wrapped)?;
    let dipoles = recorded.into_inner();
    if dipoles.len() != trajectory.evaluations {
        return Err(QError::Internal {
            location: "qemicore-opt/md/infrared".into(),
            message: format!(
                "{} dipoles recorded for {} evaluations",
                dipoles.len(),
                trajectory.evaluations
            ),
        });
    }
    let series = DipoleSeries {
        dt_fs: trajectory.dt_fs,
        dipoles,
        temperature_k: trajectory.temperature_k,
    };
    Ok((trajectory, series))
}

/// Taper applied to the autocorrelation before the transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Window {
    /// `w(τ) = ½(1 + cos(πτ/(L+1)))`: no truncation ripple, about twice the
    /// rectangular line width.
    #[default]
    Hann,
    /// No taper: the narrowest lines and sinc side lobes.
    Rectangular,
}

/// Which derivation the absorption line shape is read under. Both give the
/// transform of the dipole-derivative autocorrelation (module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantumCorrection {
    /// The classical line shape: a classical dipole in a classical field.
    #[default]
    None,
    /// The harmonic correction `βħω/(1 − e^{−βħω})` on the dipole spectrum
    /// under the quantum prefactor `ω(1 − e^{−βħω})`: the same line shape,
    /// at any temperature.
    Harmonic,
}

impl QuantumCorrection {
    /// The factor on the dipole-derivative line shape: one for both, since
    /// the harmonic correction and the quantum absorption prefactor multiply
    /// to the `ω²` that line shape already carries.
    #[must_use]
    pub const fn line_shape_factor(self) -> f64 {
        match self {
            Self::None | Self::Harmonic => 1.0,
        }
    }
}

/// Controls of [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Taper.
    pub window: Window,
    /// Maximum lag as a fraction of the series length, in `(0, 1)`.
    pub max_lag_fraction: f64,
    /// Zero-padding factor of the cosine transform (≥ 1).
    pub padding: usize,
    /// Line-shape correction.
    pub quantum_correction: QuantumCorrection,
    /// Highest wavenumber reported, cm⁻¹ (capped at the Nyquist limit).
    pub max_wavenumber: f64,
    /// Lowest wavenumber searched for peaks, cm⁻¹.
    pub min_wavenumber: f64,
    /// Peak threshold relative to the strongest point.
    pub peak_threshold: f64,
    /// Consecutive blocks for the statistical error of peak positions; one
    /// means none.
    pub blocks: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            window: Window::Hann,
            max_lag_fraction: 0.5,
            padding: 8,
            quantum_correction: QuantumCorrection::None,
            max_wavenumber: 4500.0,
            min_wavenumber: 50.0,
            peak_threshold: 0.02,
            blocks: 1,
        }
    }
}

/// One band of the spectrum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    /// Interpolated position, cm⁻¹.
    pub wavenumber: f64,
    /// Height relative to the strongest point.
    pub height: f64,
    /// Full width at half maximum, cm⁻¹ (window and length included).
    pub fwhm: f64,
    /// Standard error of the position over blocks, cm⁻¹, when blocks ≥ 2
    /// and the band was found in at least two of them.
    pub sigma: Option<f64>,
    /// Blocks the band was found in.
    pub blocks_found: usize,
}

/// An MD infrared spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// Wavenumber grid, cm⁻¹, from zero.
    pub wavenumbers: Vec<f64>,
    /// Intensity, normalized to a maximum of one.
    pub intensity: Vec<f64>,
    /// Bands, ascending in wavenumber.
    pub peaks: Vec<Peak>,
    /// Natural resolution `1/(c L Δt)`, cm⁻¹.
    pub resolution: f64,
    /// Nyquist limit `1/(2 c Δt)`, cm⁻¹.
    pub nyquist: f64,
    /// Samples used.
    pub samples: usize,
    /// Maximum lag `L`, samples.
    pub max_lag: usize,
}

/// Compute the infrared spectrum and its peaks from a dipole series.
///
/// # Errors
/// Refuses invalid settings, a non-positive time step, fewer than
/// [`MIN_SAMPLES`] dipoles (per block when blocking), non-finite dipoles, and
/// propagates FFT, memory and cancellation errors.
pub fn run(ctx: &Ctx, series: &DipoleSeries, settings: Settings) -> Result<Spectrum> {
    ctx.check_cancelled()?;
    validate(series, &settings)?;
    let mut spectrum = analyse(ctx, &series.dipoles, series, &settings)?;
    if settings.blocks >= 2 {
        let length = series.dipoles.len() / settings.blocks;
        if length < MIN_SAMPLES {
            return Err(invalid("blocks", "too many blocks for the series length"));
        }
        let mut positions: Vec<Vec<f64>> = vec![Vec::new(); spectrum.peaks.len()];
        for b in 0..settings.blocks {
            ctx.check_cancelled()?;
            let block = &series.dipoles[b * length..(b + 1) * length];
            let part = analyse(ctx, block, series, &settings)?;
            for (k, peak) in spectrum.peaks.iter().enumerate() {
                let nearest = part
                    .peaks
                    .iter()
                    .filter(|p| {
                        (p.wavenumber - peak.wavenumber).abs() <= peak.fwhm.max(part.resolution)
                    })
                    .min_by(|a, c| {
                        (a.wavenumber - peak.wavenumber)
                            .abs()
                            .total_cmp(&(c.wavenumber - peak.wavenumber).abs())
                    });
                if let Some(p) = nearest {
                    positions[k].push(p.wavenumber);
                }
            }
        }
        for (peak, found) in spectrum.peaks.iter_mut().zip(&positions) {
            peak.blocks_found = found.len();
            if found.len() >= 2 {
                let n = found.len() as f64;
                let mean = found.iter().sum::<f64>() / n;
                let variance = found.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
                peak.sigma = Some((variance / n).sqrt());
            }
        }
    }
    Ok(spectrum)
}

fn validate(series: &DipoleSeries, s: &Settings) -> Result<()> {
    if !(series.dt_fs.is_finite() && series.dt_fs > 0.0) {
        return Err(invalid("dt_fs", "must be positive and finite"));
    }
    if series.dipoles.len() < MIN_SAMPLES {
        return Err(invalid(
            "dipoles",
            format!("need at least {MIN_SAMPLES} samples"),
        ));
    }
    if series.dipoles.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid("dipoles", "must be finite"));
    }
    if !(s.max_lag_fraction > 0.0 && s.max_lag_fraction < 1.0)
        || s.padding == 0
        || s.padding > 64
        || !(s.max_wavenumber.is_finite() && s.max_wavenumber > 0.0)
        || !(s.min_wavenumber.is_finite() && s.min_wavenumber >= 0.0)
        || !(s.peak_threshold > 0.0 && s.peak_threshold < 1.0)
        || s.blocks == 0
    {
        return Err(invalid(
            "settings",
            "lag fraction and threshold in (0, 1), padding 1..=64, positive wavenumbers, blocks >= 1",
        ));
    }
    Ok(())
}

/// The smallest 2/3/5-smooth integer not below `n`.
fn smooth(n: usize) -> usize {
    let mut m = n.max(1);
    loop {
        let mut r = m;
        for p in [2, 3, 5] {
            while r.is_multiple_of(p) {
                r /= p;
            }
        }
        if r == 1 {
            return m;
        }
        m += 1;
    }
}

fn transform(ctx: &Ctx, input: &[[f64; 2]], direction: Direction) -> Result<Vec<[f64; 2]>> {
    let plan = Plan::new([1, 1, input.len()])?;
    Ok(plan.transform(ctx, input, direction)?.values().to_vec())
}

fn analyse(
    ctx: &Ctx,
    dipoles: &[[f64; 3]],
    series: &DipoleSeries,
    s: &Settings,
) -> Result<Spectrum> {
    let n = dipoles.len();
    let dt = series.dt_fs;
    // Central-difference time derivative (one-sided at the ends), e·bohr/fs.
    let derivative: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            let (a, b, span) = match i {
                0 => (0, 1, dt),
                _ if i == n - 1 => (n - 2, n - 1, dt),
                _ => (i - 1, i + 1, 2.0 * dt),
            };
            std::array::from_fn(|k| (dipoles[b][k] - dipoles[a][k]) / span)
        })
        .collect();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the fraction is in (0, 1) and n is a slice length"
    )]
    let lag = ((s.max_lag_fraction * n as f64) as usize).clamp(2, n - 1);
    // Unbiased autocorrelation through one zero-padded FFT per component.
    let m = smooth(2 * n);
    let k_len = smooth(s.padding * 2 * (lag + 1));
    let _memory = Reservation::new(ctx, ((3 * m + 2 * k_len) * 16 + 4096) as u64)?;
    let mut power = vec![0.0; m];
    for c in 0..3 {
        ctx.check_cancelled()?;
        let mut x = vec![[0.0; 2]; m];
        for (slot, d) in x.iter_mut().zip(&derivative) {
            slot[0] = d[c];
        }
        let f = transform(ctx, &x, Direction::Forward)?;
        for (p, v) in power.iter_mut().zip(&f) {
            *p += v[0] * v[0] + v[1] * v[1];
        }
    }
    let input: Vec<[f64; 2]> = power.iter().map(|&p| [p, 0.0]).collect();
    let raw = transform(ctx, &input, Direction::Inverse)?;
    let correlation: Vec<f64> = (0..=lag).map(|t| raw[t][0] / (n - t) as f64).collect();
    // Windowed, even extension, cosine transform by FFT.
    let mut even = vec![[0.0; 2]; k_len];
    for (t, c) in correlation.iter().enumerate() {
        let w = match s.window {
            Window::Hann => {
                0.5 * (1.0 + (std::f64::consts::PI * t as f64 / (lag + 1) as f64).cos())
            }
            Window::Rectangular => 1.0,
        };
        even[t][0] = c * w;
        if t > 0 {
            even[k_len - t][0] = c * w;
        }
    }
    let line = transform(ctx, &even, Direction::Forward)?;
    let dt_s = dt * 1e-15;
    let spacing = 1.0 / (k_len as f64 * dt_s * CM_PER_SECOND);
    let nyquist = 1.0 / (2.0 * dt_s * CM_PER_SECOND);
    let top = s.max_wavenumber.min(nyquist);
    let mut wavenumbers = Vec::new();
    let mut intensity = Vec::new();
    for (k, v) in line.iter().enumerate().take(k_len / 2 + 1) {
        let nu = k as f64 * spacing;
        if nu > top {
            break;
        }
        // Divide out the central difference's transfer function
        // (sin x / x)², x = ωΔt, so the line shape is ω² times the dipole
        // spectrum; above half the Nyquist limit the division would amplify
        // noise and is not applied.
        let x = std::f64::consts::TAU * CM_PER_SECOND * nu * dt_s;
        let transfer = if k == 0 || x >= std::f64::consts::FRAC_PI_2 {
            1.0
        } else {
            (x / x.sin()).powi(2)
        };
        // The line shape is already ω² times the dipole spectrum, which is
        // what the harmonic correction makes of the quantum absorption
        // formula; the correction is not applied to it again.
        let factor = transfer * s.quantum_correction.line_shape_factor();
        wavenumbers.push(nu);
        intensity.push(v[0] * factor);
    }
    let largest = intensity.iter().copied().fold(0.0_f64, f64::max);
    if !(largest.is_finite() && largest > 0.0) {
        return Err(QError::Numeric {
            operation: "md.infrared".into(),
            message: "the spectrum has no positive intensity; the dipole does not oscillate".into(),
        });
    }
    for v in &mut intensity {
        *v /= largest;
    }
    let peaks = find_peaks(&wavenumbers, &intensity, spacing, s);
    Ok(Spectrum {
        wavenumbers,
        intensity,
        peaks,
        resolution: 1.0 / (lag as f64 * dt_s * CM_PER_SECOND),
        nyquist,
        samples: n,
        max_lag: lag,
    })
}

fn find_peaks(nu: &[f64], y: &[f64], spacing: f64, s: &Settings) -> Vec<Peak> {
    let mut peaks = Vec::new();
    for k in 1..y.len().saturating_sub(1) {
        let (a, b, c) = (y[k - 1], y[k], y[k + 1]);
        if !(b > a && b >= c && b >= s.peak_threshold && nu[k] >= s.min_wavenumber) {
            continue;
        }
        // Three-point vertex: on the logarithm (exact for a Gaussian line)
        // when all three are positive, else on the values.
        let (la, lb, lc) = if a > 0.0 && c > 0.0 {
            (a.ln(), b.ln(), c.ln())
        } else {
            (a, b, c)
        };
        let curvature = la - 2.0 * lb + lc;
        let delta = if curvature < 0.0 {
            (0.5 * (la - lc) / curvature).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let half = 0.5 * b;
        // Half-maximum crossings, walking outward and interpolating linearly.
        let crossing = |outward: &mut dyn Iterator<Item = usize>, sign: f64| -> Option<f64> {
            let mut i = k;
            for j in outward {
                if y[j] < half {
                    let fraction = (y[i] - half) / (y[i] - y[j]);
                    return Some(nu[i] + sign * fraction * spacing);
                }
                i = j;
            }
            None
        };
        let fwhm = match (
            crossing(&mut (0..k).rev(), -1.0),
            crossing(&mut (k + 1..y.len()), 1.0),
        ) {
            (Some(l), Some(r)) => r - l,
            _ => f64::NAN,
        };
        peaks.push(Peak {
            wavenumber: nu[k] + delta * spacing,
            height: b,
            fwhm,
            sigma: None,
            blocks_found: 0,
        });
    }
    peaks
}

/// A reference band position (harmonic, VPT2, VCI or experiment).
#[derive(Debug, Clone, PartialEq)]
pub struct Band {
    /// Label carried into the comparison.
    pub label: String,
    /// Position, cm⁻¹.
    pub wavenumber: f64,
}

/// The MD-versus-reference gap of one band.
#[derive(Debug, Clone, PartialEq)]
pub struct BandGap {
    /// The reference band's label.
    pub label: String,
    /// Reference position, cm⁻¹.
    pub reference: f64,
    /// Matched MD peak, cm⁻¹, if one lies within the tolerance.
    pub md: Option<f64>,
    /// `md − reference`, cm⁻¹.
    pub gap: Option<f64>,
    /// The MD peak's statistical standard error, cm⁻¹, when blocked.
    pub sigma: Option<f64>,
    /// The spectrum's natural resolution, cm⁻¹ — a gap well inside it is not
    /// resolved.
    pub resolution: f64,
}

impl BandGap {
    /// The gap as a signed model-error term on the reference transition
    /// energy, Hartree: the reference would have to move by `gap` to reach
    /// the MD band. Heuristic, because classical MD carries its own known
    /// bias (no zero-point energy). `None` when no peak matched.
    #[must_use]
    pub fn term(&self) -> Option<ErrorTerm> {
        let gap = self.gap? / WAVENUMBERS_PER_HARTREE;
        let mut term = ErrorTerm::asymmetric(
            TermKind::Method,
            (-gap).max(0.0),
            gap.max(0.0),
            ConfidenceBasis::Heuristic,
        );
        term.source = Some(format!("md-ir band gap: {}", self.label));
        Some(term)
    }
}

/// Match each reference band to the nearest MD peak within `tolerance`
/// (cm⁻¹) and report the gap. Each peak serves at most the nearest band.
///
/// # Errors
/// Refuses a non-positive or non-finite tolerance and non-finite bands.
pub fn compare(spectrum: &Spectrum, bands: &[Band], tolerance: f64) -> Result<Vec<BandGap>> {
    if !(tolerance.is_finite() && tolerance > 0.0)
        || bands.iter().any(|b| !b.wavenumber.is_finite())
    {
        return Err(invalid(
            "tolerance",
            "positive tolerance and finite bands required",
        ));
    }
    let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
    for (b, band) in bands.iter().enumerate() {
        for (p, peak) in spectrum.peaks.iter().enumerate() {
            let d = (peak.wavenumber - band.wavenumber).abs();
            if d <= tolerance {
                pairs.push((b, p, d));
            }
        }
    }
    pairs.sort_by(|x, y| x.2.total_cmp(&y.2));
    let mut matched: Vec<Option<usize>> = vec![None; bands.len()];
    let mut used = vec![false; spectrum.peaks.len()];
    for (b, p, _) in pairs {
        if matched[b].is_none() && !used[p] {
            matched[b] = Some(p);
            used[p] = true;
        }
    }
    Ok(bands
        .iter()
        .zip(&matched)
        .map(|(band, m)| {
            let peak = m.map(|p| spectrum.peaks[p]);
            BandGap {
                label: band.label.clone(),
                reference: band.wavenumber,
                md: peak.map(|p| p.wavenumber),
                gap: peak.map(|p| p.wavenumber - band.wavenumber),
                sigma: peak.and_then(|p| p.sigma),
                resolution: spectrum.resolution,
            }
        })
        .collect())
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("md.infrared.{field}"),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
