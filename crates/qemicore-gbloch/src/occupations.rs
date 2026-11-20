//! Band occupations: fixed filling, and Fermi–Dirac, Gaussian,
//! Methfessel–Paxton and Marzari–Vanderbilt (cold) smearing with the
//! entropy each one carries.
//!
//! # The schemes
//!
//! With `x = (ε − μ)/σ` and `σ` the width in Hartree:
//!
//! | scheme | occupation `f(x)` | entropy `s(x)` |
//! |---|---|---|
//! | Fermi–Dirac | `1/(eˣ + 1)` | `−[f ln f + (1 − f) ln(1 − f)]` |
//! | Gaussian | `½ erfc(x)` | `exp(−x²)/(2√π)` |
//! | Methfessel–Paxton, order `N` | `½ erfc(x) + Σ_{n=1}^{N} A_n H_{2n−1}(x) e^{−x²}` | `½ A_N H_{2N}(x) e^{−x²}` |
//! | cold, `u = x + 1/√2` | `½ erfc(u) + e^{−u²}/√(2π)` | `u e^{−u²}/√(2π)` |
//!
//! with `A_n = (−1)ⁿ/(n! 4ⁿ √π)` and `H_m` the Hermite polynomials
//! (`H₀ = 1`, `H₁ = 2x`, `H_{m+1} = 2x H_m − 2m H_{m−1}`). Gaussian smearing
//! is Methfessel–Paxton of order zero. The cold occupation is written for
//! `x = (ε − μ)/σ`; Marzari and Vanderbilt write it in `(μ − ε)/σ`, which
//! moves the shift `1/√2` to the other side.
//!
//! Every scheme satisfies `ds/dx = x df/dx`, and `s` vanishes far from the
//! Fermi level. For Methfessel–Paxton it follows from
//! `d/dx[H_m e^{−x²}] = −H_{m+1} e^{−x²}`, `x H_{2n} = ½ H_{2n+1} + 2n H_{2n−1}`
//! and `2n A_n = −½ A_{n−1}`, which make the sum telescope; for cold
//! smearing from differentiating both columns. With `g` electrons per state
//! (two for a restricted channel, one for a spin channel), the entropy per
//! cell `S = (g/N_k) Σ s` and the free energy `F = E − σS`, the identity
//! makes `F` stationary in the occupations at a fixed electron count exactly
//! when every occupation is `f((ε − μ)/σ)` of its own band energy: a cycle
//! that fills the bands of its Fock matrix this way minimises its free
//! energy, and at self-consistency `dF/dσ = −S` (the envelope theorem), which
//! the test suite checks by finite differences of converged free energies.
//!
//! # The zero-width estimate
//!
//! For a smooth density of states, if `F(σ) = E₀ + c σ^p + …` then
//! `S = −dF/dσ = −p c σ^{p−1}` and `E = F + σS = E₀ + (1 − p) c σ^p`, so
//! `E₀ = [E + (p − 1) F]/p` to that order. `p = 2` for Fermi–Dirac and
//! Gaussian smearing, which gives `(E + F)/2`; `p = 2N + 2` for
//! Methfessel–Paxton of order `N`, whose broadened delta function has
//! vanishing moments `∫ x^{2n} δ̃ = 0` for `1 ≤ n ≤ N`, which gives
//! `(E + 3F)/4` at first order; and `p = 3` for cold smearing, whose free
//! energy has no `σ²` term, which gives `(E + 2F)/3`. The tests measure each
//! `p` on a model density of states. It is an estimate: a gapped state at a
//! width far below the gap has `S`, and with it the correction,
//! exponentially small, and a metal sampled on a coarse mesh has no smooth
//! density of states.
//!
//! # The Fermi level
//!
//! The electron count `N(μ) = (g/N_k) Σ f((ε − μ)/σ)` is continuous for every
//! scheme, zero below every band and full above, so bisection in a bracket
//! forty widths beyond every band (where every occupation is zero or one to
//! below `1e-15`) reaches a root. For Fermi–Dirac and Gaussian smearing `N`
//! is strictly increasing and the root is unique. Methfessel–Paxton
//! occupations leave `[0, 1]` and cold ones exceed one, so their `N(μ)` need
//! not be monotone and the root need not be unique — with a width small
//! against the spacing of the levels near the Fermi level, two different
//! levels can hold the count. For those two schemes `N(μ) − N_el` is
//! therefore sampled every quarter width across the bracket (or across 2048
//! widths about the root, if the bracket is wider), every sign change is
//! bisected to its root, and a root whose occupations differ from those of
//! the first by more than `1e-6` refuses the filling. Roots with the same
//! occupations — anywhere on the plateau of a gap, or beside a band edge
//! where an occupation passes through exactly zero or one — are the same
//! state and are accepted. The root is also refused if the count it reaches is
//! off by more than `1e-10` times the electron count per cell; nothing is
//! renormalised.
use qemicore_common::{QError, Result};
use qemicore_tensor::special::erfc;

/// Reduced distance from the Fermi level at which the bracket of the
/// bisection is placed: `|f(±40) − θ(∓40)| < 1e-15` for every scheme and
/// order offered.
const BRACKET: f64 = 40.0;

/// Highest Methfessel–Paxton order offered.
pub const MAX_METHFESSEL_PAXTON_ORDER: u32 = 4;

/// Largest difference of any occupation between two roots of the electron
/// count that are taken for the same state.
const SAME_STATE: f64 = 1e-6;

/// Most samples of `N(μ)` taken to check the uniqueness of the Fermi level.
const UNIQUENESS_SAMPLES: usize = 8192;

/// Largest allowed error of the electron count at the Fermi level returned,
/// per cell.
const COUNT_TOLERANCE: f64 = 1e-10;

/// Smallest smearing width accepted, in Hartree.
pub const MIN_WIDTH: f64 = 1e-6;
/// Largest smearing width accepted, in Hartree.
pub const MAX_WIDTH: f64 = 1.0;

/// How the bands are filled.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Occupations {
    /// The lowest bands filled at every k-point: an insulator. A converged
    /// state whose gap is below [`crate::Settings::minimum_gap`] is refused.
    #[default]
    Fixed,
    /// Fermi–Dirac occupations of the given width `k_B T`, in Hartree.
    FermiDirac {
        /// Smearing width in Hartree.
        width: f64,
    },
    /// Gaussian smearing of the given width, in Hartree.
    Gaussian {
        /// Smearing width in Hartree.
        width: f64,
    },
    /// Methfessel–Paxton smearing of order `1..=`[`MAX_METHFESSEL_PAXTON_ORDER`]
    /// and the given width, in Hartree.
    MethfesselPaxton {
        /// Order `N` of the Hermite expansion.
        order: u32,
        /// Smearing width in Hartree.
        width: f64,
    },
    /// Marzari–Vanderbilt cold smearing of the given width, in Hartree.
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
            | Self::MethfesselPaxton { width, .. }
            | Self::Cold { width } => Some(width),
        }
    }

    /// Name of the scheme, as results and refusals spell it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::FermiDirac { .. } => "Fermi-Dirac",
            Self::Gaussian { .. } => "Gaussian",
            Self::MethfesselPaxton { .. } => "Methfessel-Paxton",
            Self::Cold { .. } => "cold",
        }
    }

    /// Whether the occupations are monotone in the band energy, which makes
    /// the Fermi level unique.
    fn monotone(self) -> bool {
        matches!(
            self,
            Self::Fixed | Self::FermiDirac { .. } | Self::Gaussian { .. }
        )
    }

    /// The power `p` of the leading width dependence of the free energy for
    /// a smooth density of states (see the module documentation).
    fn power(self) -> f64 {
        match self {
            Self::Fixed | Self::FermiDirac { .. } | Self::Gaussian { .. } => 2.0,
            Self::MethfesselPaxton { order, .. } => f64::from(2 * order + 2),
            Self::Cold { .. } => 3.0,
        }
    }

    /// Occupation and entropy of one state at reduced energy `x = (ε − μ)/σ`.
    /// Fixed filling is the zero-width step, with no entropy.
    #[must_use]
    pub fn state(self, x: f64) -> (f64, f64) {
        match self {
            Self::Fixed => (if x <= 0.0 { 1.0 } else { 0.0 }, 0.0),
            Self::FermiDirac { .. } => {
                // From the smaller of f and 1 − f, so that neither logarithm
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
            Self::Gaussian { .. } => (
                0.5 * erfc(x),
                (-x * x).exp() / (2.0 * std::f64::consts::PI.sqrt()),
            ),
            Self::MethfesselPaxton { order, .. } => {
                // H_m by the recurrence H_{m+1} = 2x H_m − 2m H_{m−1}, two
                // steps per order: H_{2k−1} enters f, H_{2N} the entropy.
                let gauss = (-x * x).exp();
                let (mut below, mut h) = (1.0, 2.0 * x);
                let mut a = 1.0 / std::f64::consts::PI.sqrt();
                let mut f = 0.5 * erfc(x);
                for k in 1..=order {
                    a *= -1.0 / (4.0 * f64::from(k));
                    f += a * h * gauss;
                    let m = f64::from(2 * k - 1);
                    (below, h) = (h, 2.0 * x * h - 2.0 * m * below);
                    if k < order {
                        (below, h) = (h, 2.0 * x * h - 2.0 * (m + 1.0) * below);
                    }
                }
                // After the last order `h` is H_{2N}.
                (f, 0.5 * a * h * gauss)
            }
            Self::Cold { .. } => {
                let u = x + std::f64::consts::FRAC_1_SQRT_2;
                let weight = (-u * u).exp() / std::f64::consts::TAU.sqrt();
                (0.5 * erfc(u) + weight, u * weight)
            }
        }
    }

    /// The zero-width estimate `[E + (p − 1)F]/p` from the internal energy
    /// `E` and the free energy `F` (`p` of the module documentation: `(E +
    /// F)/2` for Fermi–Dirac and Gaussian smearing); `E` itself for fixed
    /// filling.
    #[must_use]
    pub fn zero_width(self, energy: f64, free: f64) -> f64 {
        if self == Self::Fixed {
            return energy;
        }
        let p = self.power();
        (energy + (p - 1.0) * free) / p
    }

    /// Refuse a width that is not finite or outside
    /// [`MIN_WIDTH`]`..=`[`MAX_WIDTH`].
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the width.
    pub fn validate(self) -> Result<()> {
        if let Self::MethfesselPaxton { order, .. } = self
            && !(1..=MAX_METHFESSEL_PAXTON_ORDER).contains(&order)
        {
            return Err(QError::InvalidInput {
                field: "gbloch.occupations.order".into(),
                message: format!(
                    "Methfessel-Paxton order {order} is outside 1..={MAX_METHFESSEL_PAXTON_ORDER} \
                     (order 0 is Gaussian smearing)"
                ),
            });
        }
        match self.width() {
            Some(width) if !(width.is_finite() && (MIN_WIDTH..=MAX_WIDTH).contains(&width)) => {
                Err(QError::InvalidInput {
                    field: "gbloch.occupations.width".into(),
                    message: format!(
                        "{width:e} Hartree is outside {MIN_WIDTH:e}..={MAX_WIDTH:e} for {} smearing",
                        self.name()
                    ),
                })
            }
            _ => Ok(()),
        }
    }
}

/// Smeared occupations of a set of channels that share one Fermi level.
#[derive(Debug, Clone, PartialEq)]
pub struct Filling {
    /// Fermi level, in Hartree.
    pub fermi_level: f64,
    /// Occupation of every band, `[channel][k][band]`, without the
    /// electrons per state: in `[0, 1]` for Fermi–Dirac and Gaussian
    /// smearing, slightly outside it for Methfessel–Paxton and above one for
    /// cold smearing.
    pub occupations: Vec<Vec<Vec<f64>>>,
    /// Entropy per cell, `(g/N_k) Σ s`, dimensionless; it may be negative
    /// for Methfessel–Paxton smearing.
    pub entropy: f64,
    /// Electrons per cell the occupations hold.
    pub electrons: f64,
}

fn count(scheme: Occupations, channels: &[&[Vec<f64>]], width: f64, scale: f64, mu: f64) -> f64 {
    let mut total = 0.0;
    for channel in channels {
        for levels in *channel {
            for &e in levels {
                total += scheme.state((e - mu) / width).0;
            }
        }
    }
    scale * total
}

/// Fill `electrons` electrons per cell into the bands `channels[c][k]`, each
/// ascending, every state holding `per_state` electrons (two in a restricted
/// channel, one in a spin channel) and every k-point weighing `1/N_k`, with
/// one Fermi level for all channels.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for fixed filling (which this function
/// does not do), a width [`Occupations::validate`] refuses, channels of
/// different k-counts, non-finite levels, `per_state` other than one or
/// two, and an electron count the bands cannot hold with at least one empty
/// state; [`QError::Numeric`] if the bisection does not reach the count.
pub fn fill(
    scheme: Occupations,
    channels: &[&[Vec<f64>]],
    per_state: u32,
    electrons: f64,
) -> Result<Filling> {
    let invalid = |message: String| QError::InvalidInput {
        field: "gbloch.occupations".into(),
        message,
    };
    scheme.validate()?;
    let Some(width) = scheme.width() else {
        return Err(invalid(
            "fixed filling has no Fermi level to solve for".into(),
        ));
    };
    let nk = channels.first().map_or(0, |c| c.len());
    if nk == 0
        || channels.iter().any(|c| c.len() != nk)
        || channels.iter().flat_map(|c| c.iter()).any(Vec::is_empty)
        || channels
            .iter()
            .flat_map(|c| c.iter().flatten())
            .any(|e| !e.is_finite())
    {
        return Err(invalid(
            "needs finite bands at every k-point of every channel".into(),
        ));
    }
    if !(1..=2).contains(&per_state) {
        return Err(invalid(format!(
            "a state holds one or two electrons, not {per_state}"
        )));
    }
    let scale = f64::from(per_state) / nk as f64;
    let states: usize = channels.iter().flat_map(|c| c.iter()).map(Vec::len).sum();
    let capacity = scale * states as f64;
    if !(electrons.is_finite() && electrons > 0.0 && electrons < capacity - 1e-9) {
        return Err(invalid(format!(
            "{electrons} electrons per cell in bands that hold {capacity}: smearing needs at least one empty state"
        )));
    }
    let levels = channels.iter().flat_map(|c| c.iter().flatten());
    let lowest = levels.clone().fold(f64::INFINITY, |m, &e| m.min(e));
    let highest = levels.fold(f64::NEG_INFINITY, |m, &e| m.max(e));
    let (mut lo, mut hi) = (lowest - BRACKET * width, highest + BRACKET * width);
    for _ in 0..400 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if count(scheme, channels, width, scale, mid) < electrons {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let fermi_level = 0.5 * (lo + hi);
    if !scheme.monotone() {
        unique(scheme, channels, width, scale, electrons, fermi_level)?;
    }
    let reached = count(scheme, channels, width, scale, fermi_level);
    if (reached - electrons).abs() > COUNT_TOLERANCE * electrons.max(1.0) {
        return Err(QError::Numeric {
            operation: "gbloch::occupations::fill".into(),
            message: format!("the Fermi level holds {reached} electrons per cell, not {electrons}"),
        });
    }
    let mut entropy = 0.0;
    let occupations = channels
        .iter()
        .map(|channel| {
            channel
                .iter()
                .map(|levels| {
                    levels
                        .iter()
                        .map(|&e| {
                            let (f, s) = scheme.state((e - fermi_level) / width);
                            entropy += s;
                            f
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Ok(Filling {
        fermi_level,
        occupations,
        entropy: scale * entropy,
        electrons: reached,
    })
}

/// Occupations of every level at the Fermi level `mu`, flattened.
fn flat(scheme: Occupations, channels: &[&[Vec<f64>]], width: f64, mu: f64) -> Vec<f64> {
    channels
        .iter()
        .flat_map(|c| c.iter().flatten())
        .map(|&e| scheme.state((e - mu) / width).0)
        .collect()
}

/// Refuse a Fermi level when another root of `N(μ) = N_el` fills the bands
/// differently: sample `N(μ) − N_el` every quarter width across the bracket,
/// or across [`UNIQUENESS_SAMPLES`] quarter widths centred on `root` if the
/// bracket is wider, bisect every sign change to its root, and compare the
/// occupations there with those at `root`. Roots with the same occupations
/// (the plateau of a gap, or the points beside a band edge where its
/// occupation passes through zero or one) are the same state.
fn unique(
    scheme: Occupations,
    channels: &[&[Vec<f64>]],
    width: f64,
    scale: f64,
    electrons: f64,
    root: f64,
) -> Result<()> {
    let levels = channels.iter().flat_map(|c| c.iter().flatten());
    let lowest = levels.clone().fold(f64::INFINITY, |m, &e| m.min(e)) - BRACKET * width;
    let highest = levels.fold(f64::NEG_INFINITY, |m, &e| m.max(e)) + BRACKET * width;
    let step = 0.25 * width;
    let half = 0.5 * step * UNIQUENESS_SAMPLES as f64;
    let (from, to) = if highest - lowest <= 2.0 * half {
        (lowest, highest)
    } else {
        ((root - half).max(lowest), (root + half).min(highest))
    };
    let tolerance = COUNT_TOLERANCE * electrons.max(1.0);
    // Beyond twelve widths every occupation differs from zero or one by less
    // than 1e-50, so only the levels within twelve widths of `μ` are
    // evaluated.
    let mut sorted: Vec<f64> = channels
        .iter()
        .flat_map(|c| c.iter().flatten())
        .copied()
        .collect();
    sorted.sort_by(f64::total_cmp);
    let reach = 12.0 * width;
    let excess = |mu: f64| {
        let first = sorted.partition_point(|&e| e < mu - reach);
        let last = sorted.partition_point(|&e| e <= mu + reach);
        let window: f64 = sorted[first..last]
            .iter()
            .map(|&e| scheme.state((e - mu) / width).0)
            .sum();
        scale * (first as f64 + window) - electrons
    };
    let sign = |d: f64| {
        if d.abs() <= tolerance {
            0
        } else if d > 0.0 {
            1
        } else {
            -1
        }
    };
    let mut brackets = Vec::new();
    let mut last: Option<(f64, i32)> = None;
    // The sampled range spans at most UNIQUENESS_SAMPLES steps.
    for i in 0..=UNIQUENESS_SAMPLES {
        let mu = from + step * i as f64;
        if mu > to + 0.5 * step {
            break;
        }
        let mu = mu.min(to);
        let here = sign(excess(mu));
        if here == 0 {
            continue;
        }
        if let Some((previous, side)) = last
            && side != here
        {
            brackets.push((previous, mu));
        }
        last = Some((mu, here));
    }
    if brackets.len() <= 1 {
        return Ok(());
    }
    let reference = flat(scheme, channels, width, root);
    for (mut lo, mut hi) in brackets {
        let rising = excess(lo) < 0.0;
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid <= lo || mid >= hi {
                break;
            }
            if (excess(mid) < 0.0) == rising {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let other = 0.5 * (lo + hi);
        let difference = flat(scheme, channels, width, other)
            .iter()
            .zip(&reference)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        if difference > SAME_STATE {
            return Err(QError::Numeric {
                operation: "gbloch::occupations::fill".into(),
                message: format!(
                    "{} smearing of width {width:e} Hartree holds {electrons} electrons per cell \
                     at the Fermi levels {root} and {other} Hartree, with occupations that differ \
                     by {difference:e}: its occupations are not monotone and the state is not \
                     defined; widen the smearing or use Fermi-Dirac or Gaussian smearing",
                    scheme.name()
                ),
            });
        }
    }
    Ok(())
}

/// What a smeared state reports beside its internal energy.
#[derive(Debug, Clone, PartialEq)]
pub struct Smeared {
    /// The scheme and its width.
    pub scheme: Occupations,
    /// Fermi level in Hartree: one, or one per spin channel when the moment
    /// is held fixed.
    pub fermi_levels: Vec<f64>,
    /// Occupation of every band, `[channel][k][band]`, of the density the
    /// reported energy belongs to (see [`Filling::occupations`] for its
    /// range).
    pub occupations: Vec<Vec<Vec<f64>>>,
    /// Entropy per cell, dimensionless.
    pub entropy: f64,
    /// `−σS`, in Hartree per cell.
    pub entropy_energy: f64,
    /// The free energy `E − σS` the cycle minimises, in Hartree per cell.
    pub energy_free: f64,
    /// The zero-width estimate of [`Occupations::zero_width`], in Hartree per
    /// cell. An estimate.
    pub energy_zero_width: f64,
}

impl Smeared {
    /// The report of a state of internal energy `energy` filled as `fillings`
    /// say: one filling, or one per spin channel.
    pub(crate) fn new(scheme: Occupations, fillings: &[&Filling], energy: f64) -> Self {
        let width = scheme.width().unwrap_or(0.0);
        let entropy: f64 = fillings.iter().map(|f| f.entropy).sum();
        let entropy_energy = -width * entropy;
        let energy_free = energy + entropy_energy;
        Self {
            scheme,
            fermi_levels: fillings.iter().map(|f| f.fermi_level).collect(),
            occupations: fillings
                .iter()
                .flat_map(|f| f.occupations.iter().cloned())
                .collect(),
            entropy,
            entropy_energy,
            energy_free,
            energy_zero_width: scheme.zero_width(energy, energy_free),
        }
    }
}

/// `g Σ_i f_i C_i C_i†` over the columns of `coefficients`.
pub(crate) fn weighted_density(
    coefficients: &crate::linalg::CMatrix,
    occupations: &[f64],
    degeneracy: f64,
) -> crate::linalg::CMatrix {
    use crate::linalg::{C, CMatrix};
    let n = coefficients.rows();
    let mut out = CMatrix::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut acc = C::ZERO;
            for (i, &f) in occupations.iter().enumerate() {
                if f != 0.0 {
                    acc += (coefficients.get(mu, i) * coefficients.get(nu, i).conj()).scale(f);
                }
            }
            out.set(mu, nu, acc.scale(degeneracy));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fd(width: f64) -> Occupations {
        Occupations::FermiDirac { width }
    }

    /// A tight-binding ring `ε_k = −2t cos(2πk/N)` at half filling: the
    /// spectrum is symmetric about zero, so the Fermi level is zero for any
    /// width and every occupation is the closed form at `ε/σ`.
    #[test]
    fn a_half_filled_ring_has_its_fermi_level_at_zero_and_closed_form_occupations() {
        let (t, n) = (0.1, 6_usize);
        let bands: Vec<Vec<f64>> = (0..n)
            .map(|k| vec![-2.0 * t * (std::f64::consts::TAU * k as f64 / n as f64).cos()])
            .collect();
        for scheme in [fd(0.03), Occupations::Gaussian { width: 0.05 }] {
            let width = scheme.width().unwrap();
            // One state per k and spin, two spins: one electron per cell.
            let filled = fill(scheme, &[&bands], 2, 1.0).expect("fill");
            assert!(filled.fermi_level.abs() < 1e-14, "{}", filled.fermi_level);
            let mut entropy = 0.0;
            for (k, levels) in bands.iter().enumerate() {
                let x = levels[0] / width;
                let closed = match scheme {
                    Occupations::FermiDirac { .. } => 1.0 / (x.exp() + 1.0),
                    _ => 0.5 * erfc(x),
                };
                assert!((filled.occupations[0][k][0] - closed).abs() < 1e-13);
                let s = match scheme {
                    Occupations::FermiDirac { .. } => {
                        -(closed * closed.ln() + (1.0 - closed) * (1.0 - closed).ln())
                    }
                    _ => (-x * x).exp() / (2.0 * std::f64::consts::PI.sqrt()),
                };
                entropy += 2.0 * s / n as f64;
            }
            assert!((filled.entropy - entropy).abs() < 1e-13);
            assert!((filled.electrons - 1.0).abs() < 1e-12);
        }
    }

    /// Two levels `0` and `Δ` holding one electron in one spin channel:
    /// `f₁ + f₂ = 1` puts the Fermi–Dirac level at `Δ/2` exactly and the
    /// lower occupation at `1/(e^{−Δ/2σ} + 1)`.
    #[test]
    fn two_levels_put_the_fermi_dirac_level_midway() {
        let (delta, width) = (0.02, 0.01);
        let bands = vec![vec![0.0, delta]];
        let filled = fill(fd(width), &[&bands], 1, 1.0).expect("fill");
        assert!((filled.fermi_level - 0.5 * delta).abs() < 1e-15);
        let f = 1.0 / ((-0.5 * delta / width).exp() + 1.0);
        assert!((filled.occupations[0][0][0] - f).abs() < 1e-15);
        assert!((filled.occupations[0][0][1] - (1.0 - f)).abs() < 1e-15);
    }

    /// `ds/dx = x df/dx` for both schemes, by central differences: the
    /// identity the stationarity of the free energy rests on.
    #[test]
    fn the_entropy_satisfies_its_defining_identity() {
        let h = 1e-5;
        for scheme in [fd(1.0), Occupations::Gaussian { width: 1.0 }] {
            for x in [-3.0, -1.2, -0.3, 0.0, 0.4, 1.7, 4.0] {
                let ds = (scheme.state(x + h).1 - scheme.state(x - h).1) / (2.0 * h);
                let df = (scheme.state(x + h).0 - scheme.state(x - h).0) / (2.0 * h);
                assert!((ds - x * df).abs() < 1e-9, "{} at {x}", scheme.name());
            }
        }
    }

    #[test]
    fn malformed_fillings_are_refused() {
        let bands = vec![vec![0.0, 1.0]];
        let code = |r: Result<Filling>| r.expect_err("refusal").code().to_string();
        assert_eq!(
            code(fill(Occupations::Fixed, &[&bands], 2, 2.0)),
            "INVALID_INPUT"
        );
        assert_eq!(code(fill(fd(0.0), &[&bands], 2, 2.0)), "INVALID_INPUT");
        assert_eq!(code(fill(fd(f64::NAN), &[&bands], 2, 2.0)), "INVALID_INPUT");
        assert_eq!(code(fill(fd(2.0), &[&bands], 2, 2.0)), "INVALID_INPUT");
        // Two states of two electrons hold four, and smearing needs an empty one.
        assert_eq!(code(fill(fd(0.01), &[&bands], 2, 4.0)), "INVALID_INPUT");
        assert_eq!(code(fill(fd(0.01), &[&bands], 3, 2.0)), "INVALID_INPUT");
        let nan = vec![vec![f64::NAN]];
        assert_eq!(code(fill(fd(0.01), &[&nan], 2, 1.0)), "INVALID_INPUT");
        let short = [vec![0.0]];
        assert_eq!(
            code(fill(
                fd(0.01),
                &[&bands, &[short[0].clone(), short[0].clone()]],
                1,
                1.0
            )),
            "INVALID_INPUT"
        );
    }

    /// Methfessel–Paxton and cold smearing.
    mod extended {
        use super::*;
        use std::f64::consts::PI;

        fn mp(order: u32) -> Occupations {
            Occupations::MethfesselPaxton { order, width: 1.0 }
        }

        const COLD: Occupations = Occupations::Cold { width: 1.0 };

        /// Orders one and two written out by hand from the table of the
        /// module documentation, and cold smearing from its two terms.
        #[test]
        fn the_occupations_and_entropies_equal_their_closed_forms() {
            let rpi = PI.sqrt();
            for x in [-3.1_f64, -1.5, -0.4, 0.0, 0.3, 1.1, 2.7] {
                let g = (-x * x).exp();
                let f1 = 0.5 * erfc(x) - x * g / (2.0 * rpi);
                let s1 = (1.0 - 2.0 * x * x) * g / (4.0 * rpi);
                let f2 = f1 + (8.0 * x * x * x - 12.0 * x) * g / (32.0 * rpi);
                let s2 = (16.0 * x.powi(4) - 48.0 * x * x + 12.0) * g / (64.0 * rpi);
                let u = x + 0.5_f64.sqrt();
                let gu = (-u * u).exp() / (2.0 * PI).sqrt();
                let cases = [
                    (mp(1), f1, s1),
                    (mp(2), f2, s2),
                    (COLD, 0.5 * erfc(u) + gu, u * gu),
                ];
                for (scheme, f, s) in cases {
                    let (ff, ss) = scheme.state(x);
                    assert!((ff - f).abs() < 1e-15, "{} f at {x}", scheme.name());
                    assert!((ss - s).abs() < 1e-15, "{} s at {x}", scheme.name());
                }
            }
        }

        /// `ds/dx = x df/dx` for every order offered and for cold smearing,
        /// by central differences; and the limits: full below, empty above,
        /// no entropy at either end.
        #[test]
        fn every_scheme_satisfies_the_entropy_identity_and_its_limits() {
            let h = 1e-5;
            let schemes = (1..=MAX_METHFESSEL_PAXTON_ORDER).map(mp).chain([COLD]);
            for scheme in schemes {
                for x in [-3.0, -1.2, -0.3, 0.0, 0.4, 1.7, 3.0] {
                    let ds = (scheme.state(x + h).1 - scheme.state(x - h).1) / (2.0 * h);
                    let df = (scheme.state(x + h).0 - scheme.state(x - h).0) / (2.0 * h);
                    assert!((ds - x * df).abs() < 1e-9, "{} at {x}", scheme.name());
                }
                let (low, high) = (scheme.state(-BRACKET), scheme.state(BRACKET));
                assert!((low.0 - 1.0).abs() < 1e-15 && high.0.abs() < 1e-15);
                assert!(low.1.abs() < 1e-15 && high.1.abs() < 1e-15);
            }
        }

        /// The broadened delta function `δ̃ = −df/dx` integrates to one, and
        /// for order `N` its even moments `∫ x^{2n} δ̃` vanish for
        /// `1 ≤ n ≤ N` and not for `n = N + 1` — the defining property of
        /// Methfessel and Paxton. By parts, `∫ x^k δ̃ = k ∫ x^{k−1} (f − θ(−x))`,
        /// on a trapezoidal rule over `[−12, 12]`. The cold occupation never
        /// goes negative, and exceeds one below the Fermi level.
        #[test]
        fn the_broadened_delta_functions_have_their_moments() {
            // 24000 steps of 1e-3 over [−12, 12].
            let (h, half) = (1e-3, 12.0);
            let points = 24_000_usize;
            let moment = |scheme: Occupations, k: i32| -> f64 {
                let mut acc = 0.0;
                for i in 0..=points {
                    let x = -half + h * i as f64;
                    let step = if x < 0.0 { 1.0 } else { 0.0 };
                    let w = if i == 0 || i == points { 0.5 } else { 1.0 };
                    acc += w * h * f64::from(k) * x.powi(k - 1) * (scheme.state(x).0 - step);
                }
                acc
            };
            for order in 1..=MAX_METHFESSEL_PAXTON_ORDER {
                let scheme = mp(order);
                // The zeroth moment from the limits: f(−∞) − f(∞) = 1.
                let n = i32::try_from(order).expect("small");
                // The rule is second order across the kink of θ at zero.
                for k in 1..=n {
                    assert!(moment(scheme, 2 * k).abs() < 1e-6, "order {order}, n {k}");
                }
                assert!(moment(scheme, 2 * n + 2).abs() > 1e-2, "order {order}");
            }
            let mut largest = 0.0_f64;
            for i in 0..=points {
                let f = COLD.state(-half + h * i as f64).0;
                assert!(f >= 0.0);
                largest = largest.max(f);
            }
            assert!(largest > 1.0);
        }

        /// A smooth density of states `g(ε) = (π/4) cos(πε/2)` on `[−1, 1]`,
        /// sampled at 2000 equal-weight quantiles, filled to 0.35 electrons:
        /// `E₀ = ½ μ₀ sin(πμ₀/2) + cos(πμ₀/2)/π − ½` in closed form. Halving
        /// the width divides `F − E₀` by `2^p` with `p` = 2, 4 and 3 for
        /// Gaussian, first-order Methfessel–Paxton and cold smearing, and
        /// the zero-width estimate is closer than either energy; as the width
        /// goes to zero every scheme reaches `E₀`.
        #[test]
        fn a_smooth_density_of_states_gives_the_stated_width_powers() {
            let n: u32 = 2_000;
            let levels: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    let q = (f64::from(i) + 0.5) / f64::from(n);
                    vec![(2.0 / PI) * (2.0 * q - 1.0).asin()]
                })
                .collect();
            let electrons: f64 = 0.35;
            let mu0 = (2.0 / PI) * (2.0 * electrons - 1.0).asin();
            let exact = 0.5 * mu0 * (PI * mu0 / 2.0).sin() + (PI * mu0 / 2.0).cos() / PI - 0.5;
            let energies = |scheme: Occupations| -> (f64, f64) {
                let filled = fill(scheme, &[&levels], 1, electrons).expect("fill");
                let energy: f64 = levels
                    .iter()
                    .zip(&filled.occupations[0])
                    .map(|(e, f)| e[0] * f[0])
                    .sum::<f64>()
                    / f64::from(n);
                (
                    energy,
                    energy - scheme.width().expect("width") * filled.entropy,
                )
            };
            let cases: [(fn(f64) -> Occupations, f64); 3] = [
                (|width| Occupations::Gaussian { width }, 2.0),
                (
                    |width| Occupations::MethfesselPaxton { order: 1, width },
                    4.0,
                ),
                (|width| Occupations::Cold { width }, 3.0),
            ];
            for (make, p) in cases {
                let wide = make(0.2);
                let (e1, f1) = energies(wide);
                let (_, f2) = energies(make(0.1));
                let measured = ((f1 - exact) / (f2 - exact)).log2();
                let estimate = wide.zero_width(e1, f1);
                println!(
                    "{}: F − E₀ {:.3e} then {:.3e}, p {measured:.3}; E − E₀ {:.3e}, estimate {:.3e}",
                    wide.name(),
                    f1 - exact,
                    f2 - exact,
                    e1 - exact,
                    estimate - exact
                );
                assert!((measured - p).abs() < 0.3, "{} p {measured}", wide.name());
                assert!((estimate - exact).abs() < 0.2 * (f1 - exact).abs());
                assert!((estimate - exact).abs() < 0.2 * (e1 - exact).abs());
                let (e, f) = energies(make(1e-2));
                assert!((e - exact).abs() < 5e-5 && (f - exact).abs() < 5e-5);
            }
        }

        /// Two levels a width apart and twenty widths apart, one electron
        /// and a hundredth: the Methfessel–Paxton count overshoots between
        /// them, so other Fermi levels hold the same count with different
        /// occupations, and the filling is refused; a gap, whose roots all
        /// give the same occupations, is accepted.
        #[test]
        fn an_ambiguous_fermi_level_is_refused_and_bad_orders_too() {
            let scheme = Occupations::MethfesselPaxton {
                order: 1,
                width: 0.05,
            };
            let apart = vec![vec![0.0, 1.0]];
            let error = fill(scheme, &[&apart], 1, 1.01).expect_err("refused");
            assert_eq!(error.code(), "NUMERIC");
            assert!(
                error.to_string().contains("more than one")
                    || error.to_string().contains("not monotone")
            );
            let gap = vec![vec![-0.5, 0.5]; 4];
            let filled = fill(scheme, &[&gap], 2, 2.0).expect("an insulator");
            assert!((filled.electrons - 2.0).abs() < 1e-12);
            for order in [0, MAX_METHFESSEL_PAXTON_ORDER + 1] {
                let bad = Occupations::MethfesselPaxton { order, width: 0.01 };
                assert_eq!(bad.validate().expect_err("order").code(), "INVALID_INPUT");
            }
            let wide = Occupations::Cold { width: 2.0 };
            assert_eq!(wide.validate().expect_err("width").code(), "INVALID_INPUT");
            // The zero-width estimates of the module documentation.
            let (e, f) = (1.0, 0.0);
            assert!((mp(1).zero_width(e, f) - 0.25).abs() < 1e-15);
            assert!((mp(2).zero_width(e, f) - 1.0 / 6.0).abs() < 1e-15);
            assert!((COLD.zero_width(e, f) - 1.0 / 3.0).abs() < 1e-15);
        }
    }
}
