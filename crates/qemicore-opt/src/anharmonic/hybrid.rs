//! Hybrid-level force fields: the harmonic part from a high level, the cubic
//! and quartic constants from a lower one, with a Duschinsky consistency
//! gate.
//!
//! # Why
//!
//! The quartic force field costs `2M² + 2M + 1` gradients, the harmonic part
//! one Hessian. Anharmonic corrections are much less sensitive to the
//! electronic-structure level than harmonic frequencies, so the benchmark of
//! Yang, Mendolicchio, Barone and Bloino takes the harmonic frequencies from
//! a double hybrid and the cubic and quartic constants from a hybrid
//! functional with a double-ζ basis, and finds 9 cm⁻¹ mean absolute error
//! against 12–13 for the hybrid alone and 50–64 for unscaled harmonic
//! frequencies.
//!
//! # The combination, and what makes it legitimate
//!
//! The constants of the two levels are derivatives along *different* normal
//! coordinates. Substituting one level's frequencies into the other's
//! constants is meaningful only when the two sets of modes are, mode by mode,
//! the same motions. [`super::duschinsky::run`] gives the rotation
//! `J = L_highᵀ L_low` between them after mass-weighted Eckart alignment. Each
//! high-level mode is matched to the low-level mode of largest `J²`, greedily
//! from the largest down; its sign follows `J`. A matched overlap `J²` below
//! [`Settings::min_overlap`] refuses the combination, one below
//! [`Settings::warn_overlap`] is reported as a warning — mixing of nearly
//! degenerate modes between levels is the typical cause, and then the
//! constants describe different motions.
//!
//! The low-level constants are then carried to the high-level dimensionless
//! coordinates. A force constant in dimensionless coordinates is the
//! mass-weighted derivative divided by `√ω` per index; keeping the
//! mass-weighted derivatives of the low level and the frequencies of the high
//! level ([`Settings::rescale`], on by default) gives
//!
//! ```text
//! φ^hyb_abc = s_a s_b s_c · φ^low_{π(a)π(b)π(c)} · Π_{x ∈ {a,b,c}} √(ω^low_{π(x)}/ω^high_x)
//! ```
//!
//! and the same for quartic constants and dipole derivatives (one factor per
//! index). Without rescaling the dimensionless constants are used as they
//! are, which is what substituting frequencies into the VPT2 formulas does.
//!
//! The full rotation of the constants by `J` is not applied: it would turn a
//! semi-diagonal quartic field into one with four distinct indices that was
//! never computed. The gate is what keeps the omission small.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use super::dipole::DipoleSurface;
use super::duschinsky::{self, State};
use super::force_field::QuarticForceField;
use super::{invalid, numeric};

/// Default overlap `J²` below which a matched pair is reported.
pub const DEFAULT_WARN_OVERLAP: f64 = 0.9;

/// Default overlap `J²` below which the combination is refused.
pub const DEFAULT_MIN_OVERLAP: f64 = 0.7;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Matched `J²` below which a warning is recorded.
    pub warn_overlap: f64,
    /// Matched `J²` below which the combination is refused.
    pub min_overlap: f64,
    /// Keep the low level's mass-weighted derivatives (rescale by the
    /// frequency ratio) rather than its dimensionless constants.
    pub rescale: bool,
    /// Largest `max |JJᵀ − 1|` accepted by the Duschinsky analysis.
    pub max_orthogonality_defect: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            warn_overlap: DEFAULT_WARN_OVERLAP,
            min_overlap: DEFAULT_MIN_OVERLAP,
            rescale: true,
            max_orthogonality_defect: duschinsky::DEFAULT_MAX_ORTHOGONALITY_DEFECT,
        }
    }
}

/// A hybrid force field and the evidence for it.
#[derive(Debug, Clone, PartialEq)]
pub struct Hybrid {
    /// High-level frequencies with the transformed low-level constants.
    pub field: QuarticForceField,
    /// The transformed low-level dipole surface, when one was given.
    pub dipole: Option<DipoleSurface>,
    /// For each high-level mode, the matched low-level mode.
    pub mapping: Vec<usize>,
    /// For each high-level mode, the sign of `J` on its match.
    pub signs: Vec<f64>,
    /// For each high-level mode, the matched `J²`.
    pub overlaps: Vec<f64>,
    /// `ω_high − ω_low` per high-level mode, cm⁻¹.
    pub frequency_shifts: Vec<f64>,
    /// The Duschinsky orthogonality defect of the pair of levels.
    pub orthogonality_defect: f64,
    /// Pairs below [`Settings::warn_overlap`], in words.
    pub warnings: Vec<String>,
}

/// Combine `high`'s harmonic analysis with `low_field`'s anharmonic constants
/// (and `low_dipole`), after checking that the two levels' modes correspond.
///
/// `low` must be the harmonic analysis `low_field` was differenced on, and
/// both states must list the same atoms in the same order.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for thresholds outside `0..=1`
///   or out of order, a field or dipole over another number of modes, a field
///   whose frequencies are not `low`'s, or a matched overlap below
///   [`Settings::min_overlap`].
/// - The errors of [`super::duschinsky::run`].
#[allow(
    clippy::too_many_lines,
    reason = "the gate, the matching and the transfer of constants and dipoles are one sequence"
)]
pub fn run(
    ctx: &Ctx,
    high: &State<'_>,
    low: &State<'_>,
    low_field: &QuarticForceField,
    low_dipole: Option<&DipoleSurface>,
    settings: &Settings,
) -> Result<Hybrid> {
    ctx.check_cancelled()?;
    let unit = |v: f64| v.is_finite() && (0.0..=1.0).contains(&v);
    if !unit(settings.warn_overlap)
        || !unit(settings.min_overlap)
        || settings.min_overlap > settings.warn_overlap
    {
        return Err(invalid(
            "hybrid.overlap",
            "expected 0 ≤ min_overlap ≤ warn_overlap ≤ 1",
        ));
    }
    let m = low_field.modes();
    if high.vibrations.wavenumbers.len() != m || low.vibrations.wavenumbers.len() != m {
        return Err(invalid(
            "hybrid.modes",
            "both harmonic analyses must have the force field's number of modes",
        ));
    }
    for (a, b) in low_field.harmonic().iter().zip(&low.vibrations.wavenumbers) {
        if (a - b).abs() > 1e-6 * a.abs().max(1.0) {
            return Err(invalid(
                "hybrid.low",
                "the low-level force field was not differenced on the low-level harmonic analysis",
            ));
        }
    }
    if low_dipole.is_some_and(|d| d.modes() != m) {
        return Err(invalid(
            "hybrid.dipole",
            "dipole surface over another number of modes",
        ));
    }
    let relation = duschinsky::run(
        ctx,
        low,
        high,
        None,
        &duschinsky::Settings {
            max_quanta: 0,
            max_orthogonality_defect: settings.max_orthogonality_defect,
        },
    )?;
    let j = &relation.rotation;
    // Greedy matching, largest J² first.
    let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(m * m);
    for a in 0..m {
        for i in 0..m {
            pairs.push((j.get(a, i).powi(2), a, i));
        }
    }
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut mapping = vec![usize::MAX; m];
    let mut used = vec![false; m];
    for (_, a, i) in pairs {
        if mapping[a] == usize::MAX && !used[i] {
            mapping[a] = i;
            used[i] = true;
        }
    }
    let overlaps: Vec<f64> = (0..m).map(|a| j.get(a, mapping[a]).powi(2)).collect();
    let signs: Vec<f64> = (0..m)
        .map(|a| {
            if j.get(a, mapping[a]) < 0.0 {
                -1.0
            } else {
                1.0
            }
        })
        .collect();
    let mut warnings = Vec::new();
    for a in 0..m {
        if overlaps[a] < settings.min_overlap {
            return Err(invalid(
                "hybrid.overlap",
                format!(
                    "high-level mode {a} ({:.1} cm⁻¹) overlaps its best low-level partner {} by \
                     J² = {:.3}, below the {:.2} required: the two levels' normal modes describe \
                     different motions and their constants cannot be combined",
                    high.vibrations.wavenumbers[a], mapping[a], overlaps[a], settings.min_overlap
                ),
            ));
        }
        if overlaps[a] < settings.warn_overlap {
            warnings.push(format!(
                "high-level mode {a} overlaps low-level mode {} by J² = {:.3}, below {:.2}",
                mapping[a], overlaps[a], settings.warn_overlap
            ));
        }
    }
    let w_high = &high.vibrations.wavenumbers;
    let w_low = low_field.harmonic();
    let factor: Vec<f64> = (0..m)
        .map(|a| {
            let ratio = if settings.rescale {
                (w_low[mapping[a]] / w_high[a]).sqrt()
            } else {
                1.0
            };
            signs[a] * ratio
        })
        .collect();
    // Inverse map: low mode → high mode.
    let mut inverse = vec![0; m];
    for (a, i) in mapping.iter().enumerate() {
        inverse[*i] = a;
    }
    let carry = |key: &[usize]| -> (Vec<usize>, f64) {
        let mut high_key: Vec<usize> = key.iter().map(|i| inverse[*i]).collect();
        let scale: f64 = high_key.iter().map(|a| factor[*a]).product();
        high_key.sort_unstable();
        (high_key, scale)
    };
    let mut cubic = BTreeMap::new();
    for (key, value) in low_field.cubic_terms() {
        let (k, scale) = carry(&key);
        cubic.insert([k[0], k[1], k[2]], value * scale);
    }
    let mut quartic = BTreeMap::new();
    for (key, value) in low_field.quartic_terms() {
        let (k, scale) = carry(&key);
        quartic.insert([k[0], k[1], k[2], k[3]], value * scale);
    }
    let field = QuarticForceField::from_parts(
        w_high.clone(),
        cubic,
        quartic,
        low_field.omitted_four_mode_quartic(),
    );
    let dipole = low_dipole.map(|d| {
        let first: Vec<[f64; 3]> = (0..m)
            .map(|a| d.first()[mapping[a]].map(|v| v * factor[a]))
            .collect();
        let mut second = BTreeMap::new();
        for (key, v) in d.second_terms() {
            let (k, scale) = carry(&key);
            second.insert([k[0], k[1]], v.map(|x| x * scale));
        }
        let mut third = BTreeMap::new();
        for (key, v) in d.third_terms() {
            let (k, scale) = carry(&key);
            third.insert([k[0], k[1], k[2]], v.map(|x| x * scale));
        }
        DipoleSurface::from_parts(first, second, third, d.omitted_three_distinct())
    });
    let frequency_shifts: Vec<f64> = (0..m).map(|a| w_high[a] - w_low[mapping[a]]).collect();
    if frequency_shifts.iter().any(|v| !v.is_finite()) {
        return Err(numeric("hybrid", "non-finite frequency"));
    }
    Ok(Hybrid {
        field,
        dipole,
        mapping,
        signs,
        overlaps,
        frequency_shifts,
        orthogonality_defect: relation.orthogonality_defect,
        warnings,
    })
}
