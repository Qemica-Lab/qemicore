//! Band occupations: fixed filling and four smearing schemes, with the
//! entropy term each one carries.
//!
//! With `x = (ε − μ)/σ` and `σ` the smearing width in Hartree:
//!
//! | scheme | occupation `f(x)` | entropy `S(x)` |
//! |---|---|---|
//! | Fermi–Dirac | `1/(eˣ + 1)` | `−[f ln f + (1−f) ln(1−f)]` |
//! | Gaussian | `½ erfc(x)` | `exp(−x²)/(2√π)` |
//! | Methfessel–Paxton, order 1 | `½ erfc(x) − x exp(−x²)/(2√π)` | `(1 − 2x²) exp(−x²)/(4√π)` |
//! | cold (Marzari–Vanderbilt) | `½ erfc(u) + exp(−u²)/√(2π)` | `u exp(−u²)/√(2π)` |
//!
//! with `u = x + 1/√2` in the last row. The cold broadening is
//! `−df/dx = exp(−u²)(1 + √2 u)/√π`: normalised, with zero first and second
//! moments, and not symmetric about the Fermi level.
//!
//! The free energy is `F = E − σ Σ w S`, and every scheme satisfies
//! `dS/dx = x df/dx`, which is what makes `F` stationary in the occupations and
//! so makes Hellmann–Feynman forces the derivative of `F`, not of `E`. The
//! `σ → 0` estimate reported with a smeared energy is `(E + F)/2` for
//! Fermi–Dirac and Gaussian smearing, `(E + 3F)/4` for first-order
//! Methfessel–Paxton and `(E + 2F)/3` for cold smearing.
//!
//! Each is the combination that cancels the scheme's leading error. From
//! `dF/dσ = −Σ w S` at fixed electron count, `E = F + σ Σ w S`, so where
//! `F = E₀ + c σᵖ` the internal energy is `E = E₀ − (p − 1) c σᵖ` and
//! `[E + (p − 1) F]/p` is `E₀` to that order. The power is the first moment of
//! the broadening that does not vanish: with `∫S dx = m₂`, `∫x S dx = m₃/2`
//! and `∫x² S dx = m₄/3` (by the identity above),
//! `F = E₀ − ½ g(μ) m₂ σ² − ⅙ g′(μ) m₃ σ³ − (1/24) g″(μ) m₄ σ⁴ − …` for a
//! smooth density of states `g`. Fermi–Dirac and Gaussian smearing have
//! `m₂ ≠ 0`, so `p = 2`. Cold smearing has `m₂ = 0` and `m₃ ≠ 0`, so `p = 3`.
//! First-order Methfessel–Paxton is symmetric with `m₂ = 0`, so `m₃ = 0` too
//! and `p = 4` (`m₄ = −¾`): the estimate is `(E + 3F)/4`, the `p = 2N + 2` of
//! order `N` that the Gaussian Bloch-orbital engine's occupations use for
//! every order. Until 2026-11-30 this module returned the cold combination
//! `(E + 2F)/3` for it, which cancels a cubic term that broadening does not
//! have and leaves a third of `F`'s quartic error with the sign reversed.
//!
//! Methfessel–Paxton and cold occupations are not monotone in `μ` and can
//! leave `[0, 1]` (cold ones only above one), so the electron count `N(μ)` can
//! have more than one root. For these two schemes the Fermi level follows dos
//! Santos and Marzari (Phys. Rev. B 107, 195122, 2023): the Gaussian level of
//! the same width, which is unique because Gaussian occupations are monotone,
//! is refined by Newton steps on `N(μ) − N` with the scheme's own broadening
//! as the derivative. That selects the root continuously connected to the
//! Gaussian one rather than whichever root a bisection bracket happens to
//! close on. A Newton step that meets a nonpositive slope, leaves the window
//! of eight widths around the Gaussian level or fails to converge in fifty
//! steps falls back to bisection over the full bracket, which returns some
//! root; Fermi–Dirac and Gaussian levels are bisected directly.

use qemicore_common::{QError, Result};
use qemicore_tensor::special::erfc;
use rayon::prelude::*;

use crate::basis::invalid;

/// How bands are filled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Occupations {
    /// The lowest bands completely filled at every k point: an insulator.
    Fixed,
    /// Fermi–Dirac distribution of the given width (`k_B T`) in Hartree.
    FermiDirac {
        /// Smearing width in Hartree.
        width: f64,
    },
    /// Gaussian smearing of the given width in Hartree.
    Gaussian {
        /// Smearing width in Hartree.
        width: f64,
    },
    /// First-order Methfessel–Paxton smearing of the given width in Hartree.
    MethfesselPaxton {
        /// Smearing width in Hartree.
        width: f64,
    },
    /// Cold smearing of Marzari, Vanderbilt, De Vita and Payne, of the given
    /// width in Hartree.
    Cold {
        /// Smearing width in Hartree.
        width: f64,
    },
}

impl Occupations {
    /// Smearing width in Hartree, or `None` for fixed filling.
    #[must_use]
    pub fn width(self) -> Option<f64> {
        match self {
            Self::Fixed => None,
            Self::FermiDirac { width }
            | Self::Gaussian { width }
            | Self::MethfesselPaxton { width }
            | Self::Cold { width } => Some(width),
        }
    }

    /// Occupation and entropy of one state at reduced energy `x = (ε − μ)/σ`.
    /// Fixed filling is the `σ → 0` step with no entropy.
    #[must_use]
    pub fn state(self, x: f64) -> (f64, f64) {
        let root_pi = std::f64::consts::PI.sqrt();
        match self {
            Self::Fixed => (if x <= 0.0 { 1.0 } else { 0.0 }, 0.0),
            Self::FermiDirac { .. } => {
                // Evaluated from the smaller of f and 1−f so neither logarithm
                // loses its argument to rounding.
                let small = 1.0 / (x.abs().exp() + 1.0);
                let f = if x > 0.0 { small } else { 1.0 - small };
                let entropy = if small > 0.0 {
                    -(small * small.ln() + (1.0 - small) * (-small).ln_1p())
                } else {
                    0.0
                };
                (f, entropy)
            }
            Self::Gaussian { .. } => (0.5 * erfc(x), (-x * x).exp() / (2.0 * root_pi)),
            Self::MethfesselPaxton { .. } => {
                let gauss = (-x * x).exp();
                (
                    0.5 * erfc(x) - x * gauss / (2.0 * root_pi),
                    (1.0 - 2.0 * x * x) * gauss / (4.0 * root_pi),
                )
            }
            Self::Cold { .. } => {
                let u = x + std::f64::consts::FRAC_1_SQRT_2;
                let gauss = (-u * u).exp() / (2.0 * std::f64::consts::PI).sqrt();
                (0.5 * erfc(u) + gauss, u * gauss)
            }
        }
    }

    /// The broadening `δ(x) = −df/dx` at reduced energy `x`; zero for fixed
    /// filling. Normalised for every scheme; negative in places for
    /// Methfessel–Paxton and cold smearing.
    #[must_use]
    pub fn broadening(self, x: f64) -> f64 {
        let root_pi = std::f64::consts::PI.sqrt();
        match self {
            Self::Fixed => 0.0,
            Self::FermiDirac { .. } => {
                let small = 1.0 / (x.abs().exp() + 1.0);
                small * (1.0 - small)
            }
            Self::Gaussian { .. } => (-x * x).exp() / root_pi,
            Self::MethfesselPaxton { .. } => (1.5 - x * x) * (-x * x).exp() / root_pi,
            Self::Cold { .. } => {
                let u = x + std::f64::consts::FRAC_1_SQRT_2;
                (-u * u).exp() * (1.0 + std::f64::consts::SQRT_2 * u) / root_pi
            }
        }
    }

    /// Whether every occupation is a monotone function of the level, so that
    /// the electron count has a single root in the Fermi level.
    #[must_use]
    pub fn monotone(self) -> bool {
        matches!(
            self,
            Self::Fixed | Self::FermiDirac { .. } | Self::Gaussian { .. }
        )
    }

    /// The `σ → 0` estimate from the internal energy `E` and free energy `F`.
    #[must_use]
    pub fn zero_width(self, energy: f64, free: f64) -> f64 {
        match self {
            Self::Fixed => energy,
            Self::FermiDirac { .. } | Self::Gaussian { .. } => 0.5 * (energy + free),
            // First order: the leading error of `F` is quartic.
            Self::MethfesselPaxton { .. } => 0.25 * (energy + 3.0 * free),
            Self::Cold { .. } => (energy + 2.0 * free) / 3.0,
        }
    }
}

/// Occupations of one group of channels sharing a Fermi level.
#[derive(Debug, Clone, PartialEq)]
pub struct Filled {
    /// Occupation of every band of every channel, without weights.
    pub occupations: Vec<Vec<f64>>,
    /// Fermi level in Hartree; for fixed filling the highest occupied level.
    pub fermi_level: f64,
    /// `−σ Σ w S`, the entropy contribution to the free energy, in Hartree.
    pub entropy_energy: f64,
}

/// Above this many states a sum over channels is split into partial sums
/// over fixed blocks of [`PARALLEL_CHANNELS`] channels, computed in parallel
/// and added in block order: deterministic at any thread count, though not
/// the same rounding as the serial sum that smaller sets keep. Every
/// self-consistent run of a few hundred k points is below it; the dense
/// meshes of [`crate::twoscale`] are above.
pub const PARALLEL_STATES: usize = 8_192;

/// Channels per block of the parallel sum.
pub const PARALLEL_CHANNELS: usize = 256;

fn serial_sum(eigenvalues: &[Vec<f64>], weights: &[f64], g: &(impl Fn(f64) -> f64 + Sync)) -> f64 {
    let mut total = 0.0;
    for (levels, &w) in eigenvalues.iter().zip(weights) {
        for &e in levels {
            total += w * g(e);
        }
    }
    total
}

/// `Σ_c w_c Σ_b g(ε_cb)` in a fixed order.
fn weighted_sum(eigenvalues: &[Vec<f64>], weights: &[f64], g: impl Fn(f64) -> f64 + Sync) -> f64 {
    let states: usize = eigenvalues.iter().map(Vec::len).sum();
    if states > PARALLEL_STATES {
        let partials: Vec<f64> = eigenvalues
            .par_chunks(PARALLEL_CHANNELS)
            .zip(weights.par_chunks(PARALLEL_CHANNELS))
            .map(|(levels, w)| serial_sum(levels, w, &g))
            .collect();
        return partials.iter().sum();
    }
    serial_sum(eigenvalues, weights, &g)
}

fn count(
    scheme: Occupations,
    eigenvalues: &[Vec<f64>],
    weights: &[f64],
    mu: f64,
    width: f64,
) -> f64 {
    weighted_sum(eigenvalues, weights, |e| scheme.state((e - mu) / width).0)
}

/// `dN/dμ = Σ w δ((ε − μ)/σ)/σ`.
fn slope(
    scheme: Occupations,
    eigenvalues: &[Vec<f64>],
    weights: &[f64],
    mu: f64,
    width: f64,
) -> f64 {
    weighted_sum(eigenvalues, weights, |e| {
        scheme.broadening((e - mu) / width)
    }) / width
}

/// The root of `N(μ) = electrons` that bisection reaches in `[low, high]`.
fn bisect(
    scheme: Occupations,
    eigenvalues: &[Vec<f64>],
    weights: &[f64],
    electrons: f64,
    width: f64,
    (mut low, mut high): (f64, f64),
) -> f64 {
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        // Adjacent doubles: every further step would leave the bracket as it is.
        if middle <= low || middle >= high {
            break;
        }
        if count(scheme, eigenvalues, weights, middle, width) < electrons {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

/// Newton steps on `N(μ) − electrons` from `start`, staying within eight
/// widths of it; `None` when a step meets a nonpositive slope, leaves that
/// window or fifty steps do not converge.
fn newton(
    scheme: Occupations,
    eigenvalues: &[Vec<f64>],
    weights: &[f64],
    electrons: f64,
    width: f64,
    start: f64,
) -> Option<f64> {
    let target = 1e-13 * electrons.max(1.0);
    let mut mu = start;
    for _ in 0..50 {
        let excess = count(scheme, eigenvalues, weights, mu, width) - electrons;
        if excess.abs() <= target {
            return Some(mu);
        }
        let derivative = slope(scheme, eigenvalues, weights, mu, width);
        if !(derivative > 0.0 && derivative.is_finite()) {
            return None;
        }
        mu -= excess / derivative;
        if !mu.is_finite() || (mu - start).abs() > 8.0 * width {
            return None;
        }
    }
    None
}

/// Fill `electrons` electrons into channels of ascending `eigenvalues`, each
/// state of channel `c` holding at most `weights[c]` electrons (k-point weight
/// times spin degeneracy).
///
/// # Errors
/// Refuses mismatched or empty inputs, a nonpositive or nonfinite width, more
/// electrons than the bands can hold, and — for fixed filling — an electron
/// count that does not fill a whole number of bands.
#[allow(clippy::too_many_lines)] // Validation, the fixed-filling branch and the bisection share one set of checks.
pub fn occupy(
    scheme: Occupations,
    eigenvalues: &[Vec<f64>],
    weights: &[f64],
    electrons: f64,
) -> Result<Filled> {
    if eigenvalues.is_empty()
        || eigenvalues.len() != weights.len()
        || eigenvalues.iter().any(Vec::is_empty)
        || eigenvalues.iter().flatten().any(|e| !e.is_finite())
        || weights.iter().any(|w| !(*w > 0.0 && w.is_finite()))
        || !(electrons >= 0.0 && electrons.is_finite())
    {
        return Err(invalid(
            "pw.occupations",
            "need finite levels, positive weights and a nonnegative electron count",
        ));
    }
    let capacity: f64 = eigenvalues
        .iter()
        .zip(weights)
        .map(|(levels, w)| w * levels.len() as f64)
        .sum();
    if electrons > capacity * (1.0 + 1e-12) {
        return Err(invalid(
            "pw.bands",
            "the bands cannot hold the electrons; add bands",
        ));
    }
    let Some(width) = scheme.width() else {
        let total_weight: f64 = weights.iter().sum();
        let filled = electrons / total_weight;
        if (filled - filled.round()).abs() > 1e-9 {
            return Err(invalid(
                "pw.occupations",
                "fixed occupations need a whole number of filled bands per k point; use smearing or spin polarisation",
            ));
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        // Nonnegative and bounded by the band count checked above.
        let filled = filled.round() as usize;
        let mut top = f64::NEG_INFINITY;
        let occupations = eigenvalues
            .iter()
            .map(|levels| {
                if filled > 0 {
                    top = top.max(levels[filled - 1]);
                }
                (0..levels.len())
                    .map(|b| if b < filled { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        return Ok(Filled {
            occupations,
            fermi_level: top,
            entropy_energy: 0.0,
        });
    };
    if !(width > 0.0 && width.is_finite()) {
        return Err(invalid(
            "pw.occupations",
            "the smearing width must be positive and finite",
        ));
    }
    let lowest = eigenvalues
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let highest = eigenvalues
        .iter()
        .flatten()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let bracket = (lowest - 40.0 * width - 1.0, highest + 40.0 * width + 1.0);
    let mu = if scheme.monotone() {
        bisect(scheme, eigenvalues, weights, electrons, width, bracket)
    } else {
        let gaussian = Occupations::Gaussian { width };
        let start = bisect(gaussian, eigenvalues, weights, electrons, width, bracket);
        newton(scheme, eigenvalues, weights, electrons, width, start)
            .unwrap_or_else(|| bisect(scheme, eigenvalues, weights, electrons, width, bracket))
    };
    let reached = count(scheme, eigenvalues, weights, mu, width);
    if (reached - electrons).abs() > 1e-9 * electrons.max(1.0) {
        return Err(QError::Numeric {
            operation: "qemicore_pw::occupations::occupy".into(),
            message: format!("Fermi-level bisection reached {reached} electrons, not {electrons}"),
        });
    }
    let mut entropy = 0.0;
    let occupations = eigenvalues
        .iter()
        .zip(weights)
        .map(|(levels, &w)| {
            levels
                .iter()
                .map(|&e| {
                    let (f, s) = scheme.state((e - mu) / width);
                    entropy += w * s;
                    f
                })
                .collect()
        })
        .collect();
    Ok(Filled {
        occupations,
        fermi_level: mu,
        entropy_energy: -width * entropy,
    })
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::needless_range_loop,
        reason = "tests compare exact values and index small fixed tables"
    )]
    use super::*;

    const SCHEMES: [Occupations; 3] = [
        Occupations::FermiDirac { width: 0.01 },
        Occupations::Gaussian { width: 0.01 },
        Occupations::MethfesselPaxton { width: 0.01 },
    ];

    /// The stationarity identity `dS/dx = x df/dx`, by central differences.
    #[test]
    fn every_scheme_makes_the_free_energy_stationary_in_the_occupations() {
        for scheme in SCHEMES {
            for &x in &[-3.1, -1.2, -0.3, 0.0, 0.4, 1.7, 2.9_f64] {
                let h = 1e-5;
                let (fp, sp) = scheme.state(x + h);
                let (fm, sm) = scheme.state(x - h);
                let ds = (sp - sm) / (2.0 * h);
                let df = (fp - fm) / (2.0 * h);
                assert!(
                    (ds - x * df).abs() < 1e-9,
                    "{scheme:?} at {x}: {ds} vs {}",
                    x * df
                );
            }
            // Limits: full far below, empty far above, no entropy at either end.
            assert!((scheme.state(-40.0).0 - 1.0).abs() < 1e-12);
            assert!(scheme.state(40.0).0.abs() < 1e-12);
            assert!(scheme.state(-40.0).1.abs() < 1e-12 && scheme.state(40.0).1.abs() < 1e-12);
            // Particle–hole symmetry of the broadening.
            let (f, _) = scheme.state(0.7);
            let (g, _) = scheme.state(-0.7);
            assert!((f + g - 1.0).abs() < 1e-14);
        }
    }

    /// Each scheme's delta function integrates to one and has zero first
    /// moment; Methfessel–Paxton order 1 also has zero second moment about its
    /// Gaussian value, which is what removes the σ² error.
    #[test]
    fn broadening_functions_have_the_stated_moments() {
        for scheme in SCHEMES {
            let h = 1e-3;
            let mut moments = [0.0; 3];
            let mut x = -40.0;
            while x < 40.0 {
                let delta = (scheme.state(x - 0.5 * h).0 - scheme.state(x + 0.5 * h).0) / h;
                moments[0] += delta * h;
                moments[1] += delta * x * h;
                moments[2] += delta * x * x * h;
                x += h;
            }
            assert!((moments[0] - 1.0).abs() < 1e-9 && moments[1].abs() < 1e-9);
            let second = match scheme {
                Occupations::FermiDirac { .. } => std::f64::consts::PI.powi(2) / 3.0,
                Occupations::Gaussian { .. } => 0.5,
                _ => 0.0,
            };
            assert!(
                (moments[2] - second).abs() < 1e-5,
                "{scheme:?}: {}",
                moments[2]
            );
        }
    }

    #[test]
    fn the_fermi_level_conserves_electrons_and_fixed_filling_is_exact() {
        let levels = vec![vec![-0.3, -0.1, 0.05, 0.2], vec![-0.25, -0.02, 0.01, 0.4]];
        let weights = [0.5, 1.5];
        for scheme in SCHEMES {
            let filled = occupy(scheme, &levels, &weights, 3.4).unwrap();
            let total: f64 = filled
                .occupations
                .iter()
                .zip(&weights)
                .map(|(f, w)| w * f.iter().sum::<f64>())
                .sum();
            assert!((total - 3.4).abs() < 1e-9);
            assert!(filled.fermi_level > -0.1 && filled.fermi_level < 0.05);
        }
        let fixed = occupy(Occupations::Fixed, &levels, &weights, 4.0).unwrap();
        assert_eq!(fixed.occupations[0], vec![1.0, 1.0, 0.0, 0.0]);
        assert_eq!(fixed.fermi_level, -0.02);
        assert_eq!(fixed.entropy_energy, 0.0);
        // A fractional band count, too many electrons, a bad width.
        assert!(occupy(Occupations::Fixed, &levels, &weights, 3.0).is_err());
        assert!(occupy(Occupations::Fixed, &levels, &weights, 9.0).is_err());
        assert!(occupy(Occupations::Gaussian { width: 0.0 }, &levels, &weights, 2.0).is_err());
        assert!(occupy(Occupations::Gaussian { width: 0.1 }, &[], &[], 2.0).is_err());
    }

    /// Cold smearing: the same stationarity identity, the limits, and the
    /// moments of its broadening (unit norm, zero first and second moment,
    /// third moment 1/√2, so it is not particle–hole symmetric).
    #[test]
    fn cold_smearing_satisfies_the_identity_and_has_its_moments() {
        let scheme = Occupations::Cold { width: 0.01 };
        for &x in &[-3.1, -1.2, -0.3, 0.0, 0.4, 1.7, 2.9_f64] {
            let h = 1e-5;
            let (fp, sp) = scheme.state(x + h);
            let (fm, sm) = scheme.state(x - h);
            let ds = (sp - sm) / (2.0 * h);
            let df = (fp - fm) / (2.0 * h);
            assert!((ds - x * df).abs() < 1e-9, "{x}: {ds} vs {}", x * df);
            // The stated closed form of the broadening.
            let u = x + std::f64::consts::FRAC_1_SQRT_2;
            let delta = (-u * u).exp() * (1.0 + 2.0_f64.sqrt() * u) / std::f64::consts::PI.sqrt();
            assert!((df + delta).abs() < 1e-9);
        }
        assert!((scheme.state(-40.0).0 - 1.0).abs() < 1e-12);
        assert!(scheme.state(40.0).0.abs() < 1e-12);
        assert!(scheme.state(-40.0).1.abs() < 1e-12 && scheme.state(40.0).1.abs() < 1e-12);
        // Occupations exceed one below the Fermi level and are never negative.
        assert!(scheme.state(-1.7).0 > 1.0);
        let h = 1e-3;
        let mut moments = [0.0; 4];
        let mut x = -40.0;
        while x < 40.0 {
            let delta = (scheme.state(x - 0.5 * h).0 - scheme.state(x + 0.5 * h).0) / h;
            assert!(scheme.state(x).0 >= 0.0);
            for (power, moment) in moments.iter_mut().enumerate() {
                *moment += delta * x.powi(power as i32) * h;
            }
            x += h;
        }
        assert!((moments[0] - 1.0).abs() < 1e-9 && moments[1].abs() < 1e-9);
        assert!(moments[2].abs() < 1e-5, "{}", moments[2]);
        assert!(
            (moments[3] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-5,
            "{}",
            moments[3]
        );
    }

    /// First-order Methfessel–Paxton against the same kind of model, with a
    /// density of states that curves — a linear one gives this broadening no
    /// error at all at any power, since its second and third moments vanish.
    /// `F − E₀` is quartic, with the coefficient `−(1/24) g″ m₄ = g″/32`
    /// (`m₄ = −¾`), and `(E + 3F)/4` removes it; the cold combination
    /// `(E + 2F)/3` this module once returned leaves a third of it.
    #[test]
    fn the_methfessel_paxton_estimate_cancels_a_quartic_error() {
        // g(ε) = 500 (1 + 0.8 ε + 4 ε²), so g″ = 4000.
        let mut levels = Vec::new();
        let mut e: f64 = -1.0;
        while e < 1.0 {
            levels.push(e);
            e += 1.0 / (500.0 * (1.0 + 0.8 * e + 4.0 * e * e));
        }
        let filled = levels.iter().filter(|&&e| e < 0.0).count();
        let electrons = filled as f64;
        let exact: f64 = levels.iter().take(filled).sum();
        let energies = |width: f64| {
            let scheme = Occupations::MethfesselPaxton { width };
            let filled = occupy(scheme, &[levels.clone()], &[1.0], electrons).unwrap();
            let internal: f64 = filled.occupations[0]
                .iter()
                .zip(&levels)
                .map(|(f, e)| f * e)
                .sum();
            let free = internal + filled.entropy_energy;
            (
                free - exact,
                scheme.zero_width(internal, free) - exact,
                (internal + 2.0 * free) / 3.0 - exact,
            )
        };
        let (free_wide, estimate_wide, cold_wide) = energies(0.2);
        let (free_narrow, estimate_narrow, _) = energies(0.1);
        let predicted = 4000.0 / 32.0;
        assert!(
            (free_wide / 0.2_f64.powi(4) - predicted).abs() < 0.1 * predicted,
            "{free_wide}"
        );
        assert!(
            (free_narrow / 0.1_f64.powi(4) - predicted).abs() < 0.1 * predicted,
            "{free_narrow}"
        );
        assert!(
            estimate_wide.abs() < 0.05 * free_wide.abs(),
            "{estimate_wide} {free_wide}"
        );
        assert!(
            estimate_narrow.abs() < 0.1 * free_narrow.abs(),
            "{estimate_narrow} {free_narrow}"
        );
        // The cubic combination leaves −⅓ of the quartic term.
        assert!(
            (cold_wide / free_wide + 1.0 / 3.0).abs() < 0.05,
            "{cold_wide} {free_wide}"
        );
    }

    /// The `σ → 0` estimates against a model with a known answer: a dense
    /// ladder of levels with a smooth, sloping density of states, filled to a
    /// fixed count. The exact zero-width energy is the sum of the lowest
    /// levels. Gaussian smearing leaves a quadratic error in `F` and cold
    /// smearing a cubic one, and each scheme's estimate removes its leading
    /// term: `F − E₀` has the coefficient the moment expansion predicts, and
    /// the estimate is at least twenty times closer than `F`.
    #[test]
    fn zero_width_estimates_cancel_the_leading_error_of_each_scheme() {
        // Levels ε_i with spacing shrinking linearly: g(ε) = 500 (1 + 0.8 ε).
        let mut levels = Vec::new();
        let mut e: f64 = -1.0;
        while e < 1.0 {
            levels.push(e);
            e += 1.0 / (500.0 * (1.0 + 0.8 * e));
        }
        let weight = 1.0;
        let filled = levels.iter().filter(|&&e| e < 0.0).count();
        let electrons = filled as f64;
        let exact: f64 = levels.iter().take(filled).sum();
        let energies = |scheme: Occupations| {
            let filled = occupy(scheme, &[levels.clone()], &[weight], electrons).unwrap();
            let internal: f64 = filled.occupations[0]
                .iter()
                .zip(&levels)
                .map(|(f, e)| f * e)
                .sum();
            let free = internal + filled.entropy_energy;
            (free - exact, scheme.zero_width(internal, free) - exact)
        };
        let (free, estimate) = energies(Occupations::Gaussian { width: 0.05 });
        // F − E₀ = −½ g m₂ σ² with g = 500 and m₂ = ½.
        assert!((free + 0.3125).abs() < 0.0125, "{free}");
        assert!(estimate.abs() < 0.05 * free.abs(), "{estimate}");
        let (free_wide, estimate_wide) = energies(Occupations::Cold { width: 0.1 });
        let (free_narrow, estimate_narrow) = energies(Occupations::Cold { width: 0.05 });
        // F − E₀ = −⅙ g′ m₃ σ³ with g′ = 400 and m₃ = 1/√2.
        let predicted = -400.0 / 6.0 * std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (free_wide / 1e-3 - predicted).abs() < 0.05 * predicted.abs(),
            "{free_wide}"
        );
        assert!(
            (free_narrow / 1.25e-4 - predicted).abs() < 0.05 * predicted.abs(),
            "{free_narrow}"
        );
        assert!(
            estimate_wide.abs() < 0.05 * free_wide.abs(),
            "{estimate_wide}"
        );
        assert!(
            estimate_narrow.abs() < 0.05 * free_narrow.abs(),
            "{estimate_narrow}"
        );
    }

    /// The broadening is `−df/dx` of every scheme, and the Newton level of the
    /// non-monotone schemes conserves the electron count and lies within a few
    /// widths of the Gaussian level.
    #[test]
    fn broadening_is_the_derivative_and_newton_levels_stay_near_the_gaussian_one() {
        let all = [
            Occupations::FermiDirac { width: 0.01 },
            Occupations::Gaussian { width: 0.01 },
            Occupations::MethfesselPaxton { width: 0.01 },
            Occupations::Cold { width: 0.01 },
        ];
        for scheme in all {
            for &x in &[-2.3, -0.8, -0.1, 0.0, 0.5, 1.9_f64] {
                let h = 1e-6;
                let df = (scheme.state(x + h).0 - scheme.state(x - h).0) / (2.0 * h);
                assert!((scheme.broadening(x) + df).abs() < 1e-8, "{scheme:?} {x}");
            }
        }
        // A metallic ladder of levels at three k points.
        let levels: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                (0..40)
                    .map(|b| -0.5 + 0.025 * f64::from(b) + 0.003 * f64::from(k))
                    .collect()
            })
            .collect();
        let weights = [0.5, 0.75, 0.75];
        for width in [0.005, 0.02, 0.06] {
            let gaussian = occupy(Occupations::Gaussian { width }, &levels, &weights, 17.3)
                .unwrap()
                .fermi_level;
            for scheme in [
                Occupations::Cold { width },
                Occupations::MethfesselPaxton { width },
            ] {
                let filled = occupy(scheme, &levels, &weights, 17.3).unwrap();
                let total: f64 = filled
                    .occupations
                    .iter()
                    .zip(&weights)
                    .map(|(f, w)| w * f.iter().sum::<f64>())
                    .sum();
                assert!((total - 17.3).abs() < 1e-10, "{scheme:?}");
                assert!(
                    (filled.fermi_level - gaussian).abs() < 3.0 * width,
                    "{scheme:?}"
                );
            }
        }
    }

    /// One level at the Fermi energy, half filled: the Fermi–Dirac entropy is
    /// `ln 2` per state and the free energy is `−σ ln 2` times the weight.
    #[test]
    fn a_half_filled_level_has_entropy_ln_two() {
        let filled = occupy(
            Occupations::FermiDirac { width: 0.02 },
            &[vec![0.1]],
            &[2.0],
            1.0,
        )
        .unwrap();
        assert!((filled.fermi_level - 0.1).abs() < 1e-10);
        assert!((filled.entropy_energy + 0.02 * 2.0 * 2.0_f64.ln()).abs() < 1e-12);
    }
}
