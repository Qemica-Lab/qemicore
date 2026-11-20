//! Resonance-threshold ensemble: the spread of every band across resonance
//! choices, with automatic escalation of unstable bands to a local selected
//! VCI.
//!
//! # The problem it answers
//!
//! A GVPT2 band depends on which couplings were called resonant, and that is
//! decided by thresholds. Yang and Bloino call the choice "a critical
//! pitfall": very low thresholds produce error compensation that is not
//! systematic, and the 2026 primary/auxiliary/spectator scheme still picks
//! the modes to treat beyond perturbation theory by hand. A single GVPT2
//! number hides all of that.
//!
//! # What is computed
//!
//! Everything below is post-processing of one quartic force field (and, for
//! intensities, one dipole surface); no electronic-structure work is added.
//!
//! 1. **The ensemble.** The polyad stage of [`super::resonance`] is rerun on
//!    the grid of Fermi two-level (Martin) thresholds × Darling–Dennison
//!    minimum couplings × Fermi coefficient thresholds of [`Settings`]
//!    (defaults: 0.1–10 cm⁻¹, 1–50 cm⁻¹, off and 0.1–0.5), and beside it the
//!    variants plain VPT2, DVPT2 (deperturbed, no diagonalisation), DCPT2 and
//!    HDCPT2 ([`super::hdcpt2`]). A member that a setting makes ill-posed (a
//!    polyad past the ceiling, an exact resonance left untreated) is counted
//!    and left out.
//! 2. **Per band** (fundamentals, and overtones and two-quanta combinations
//!    when asked): the reference value — GVPT2 with
//!    [`Settings::reference`], by default the literature protocol of
//!    [`super::resonance::Settings::literature`] — the smallest and largest
//!    member values and their spread, the same for intensities when a dipole
//!    surface is given, and the weight of the leading state in the
//!    reference polyad (its mixing).
//! 3. **Escalation.** A band escalates when its frequency spread exceeds
//!    [`Settings::frequency_tolerance`], its relative intensity spread
//!    exceeds [`Settings::intensity_tolerance`], or its leading weight is
//!    below [`Settings::min_weight`]. Its local mode set is every mode
//!    excited in a state of its reference polyad, plus the strongest couplers
//!    `τ` by `max_i |φ_iiτ|/ω_τ` over that set — the screening parameter
//!    Barone, Lazzari and Mendolicchio use for auxiliary modes — up to
//!    [`Escalation::couplers`] above [`Escalation::min_coupling`], cut to
//!    [`Escalation::max_modes`] with the band's own excited modes always
//!    kept. A selected
//!    VCI ([`super::selected_vci`]) on the force field restricted to those
//!    modes gives the band as the state of largest weight on its
//!    configuration; the contribution of the modes left out is restored
//!    additively from GVPT2,
//!    `ν = ν_VCI(local) + [ν_GVPT2(full) − ν_GVPT2(local)]`, and the
//!    selected VCI's second-order correction to the excitation is the band's
//!    residual error.
//!
//! Every band then carries a value, its spread across resonance choices, the
//! treatment it received, and a residual error where one was computed.
//!
//! # What the error bars are and are not
//!
//! The spread is a model-form sensitivity, not a confidence interval: it says
//! how much the answer depends on choices the method leaves open. The
//! residual error of an escalated band is the selection error of its local
//! VCI, which does not cover the truncation to local modes (estimated only by
//! the additive GVPT2 term) or the force field's own error.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;

use super::dipole::DipoleSurface;
use super::force_field::QuarticForceField;
use super::gvpt2::{self, Treatment};
use super::intensity::{self, compositions};
use super::resonance::{self, DarlingDennison, Resonances};
use super::selected_vci;
use super::{OmittedTerm, hdcpt2, invalid, watson};

/// Default Martin-threshold grid, cm⁻¹.
pub const DEFAULT_MARTIN_GRID: [f64; 5] = [0.1, 0.3, 1.0, 3.0, 10.0];

/// Default Darling–Dennison minimum-coupling grid, cm⁻¹.
pub const DEFAULT_DD_GRID: [f64; 5] = [1.0, 3.0, 10.0, 30.0, 50.0];

/// Default Fermi coefficient grid (`None` = test off).
pub const DEFAULT_COEFFICIENT_GRID: [Option<f64>; 4] = [None, Some(0.1), Some(0.3), Some(0.5)];

/// Default frequency spread above which a band escalates, cm⁻¹.
pub const DEFAULT_FREQUENCY_TOLERANCE: f64 = 5.0;

/// Default relative intensity spread above which a band escalates.
pub const DEFAULT_INTENSITY_TOLERANCE: f64 = 0.5;

/// Intensity below which relative spreads are measured against this floor,
/// km/mol, so dark bands do not escalate on noise.
pub const DEFAULT_INTENSITY_FLOOR: f64 = 1.0;

/// Default leading polyad weight below which a band escalates.
pub const DEFAULT_MIN_WEIGHT: f64 = 0.8;

/// How an unstable band is escalated.
#[derive(Debug, Clone, PartialEq)]
pub struct Escalation {
    /// Largest number of coupler modes added to the polyad's modes.
    pub couplers: usize,
    /// Smallest `max_i |φ_iiτ|/ω_τ` of an added coupler.
    pub min_coupling: f64,
    /// Largest number of local modes.
    pub max_modes: usize,
    /// Harmonic-oscillator levels kept per local mode.
    pub levels: usize,
    /// The selected VCI; its targets and states are set per band.
    pub vci: selected_vci::Settings,
}

impl Default for Escalation {
    fn default() -> Self {
        Self {
            couplers: 2,
            min_coupling: 0.02,
            max_modes: 8,
            levels: 10,
            vci: selected_vci::Settings {
                selection_threshold: 0.5,
                pt2_threshold: 0.01,
                ..selected_vci::Settings::default()
            },
        }
    }
}

/// Controls for [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The GVPT2 settings whose values are reported.
    pub reference: resonance::Settings,
    /// Fermi two-level thresholds, cm⁻¹.
    pub martin_grid: Vec<f64>,
    /// Darling–Dennison minimum couplings (1–1 and 2–2 alike), cm⁻¹.
    pub dd_grid: Vec<f64>,
    /// Fermi coefficient thresholds.
    pub coefficient_grid: Vec<Option<f64>>,
    /// Add VPT2, DVPT2, DCPT2 and HDCPT2 to the ensemble.
    pub variants: bool,
    /// Largest total quanta of a band: 1 for fundamentals, 2 adds overtones
    /// and combinations.
    pub max_quanta: usize,
    /// See [`DEFAULT_FREQUENCY_TOLERANCE`].
    pub frequency_tolerance: f64,
    /// See [`DEFAULT_INTENSITY_TOLERANCE`].
    pub intensity_tolerance: f64,
    /// See [`DEFAULT_INTENSITY_FLOOR`].
    pub intensity_floor: f64,
    /// See [`DEFAULT_MIN_WEIGHT`].
    pub min_weight: f64,
    /// Escalate unstable bands; `None` reports them unescalated.
    pub escalation: Option<Escalation>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            reference: resonance::Settings::literature(),
            martin_grid: DEFAULT_MARTIN_GRID.to_vec(),
            dd_grid: DEFAULT_DD_GRID.to_vec(),
            coefficient_grid: DEFAULT_COEFFICIENT_GRID.to_vec(),
            variants: true,
            max_quanta: 1,
            frequency_tolerance: DEFAULT_FREQUENCY_TOLERANCE,
            intensity_tolerance: DEFAULT_INTENSITY_TOLERANCE,
            intensity_floor: DEFAULT_INTENSITY_FLOOR,
            min_weight: DEFAULT_MIN_WEIGHT,
            escalation: Some(Escalation::default()),
        }
    }
}

/// Why a band escalated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// Frequency spread above tolerance.
    FrequencySpread,
    /// Relative intensity spread above tolerance.
    IntensitySpread,
    /// Leading polyad weight below the minimum.
    Mixing,
}

/// The treatment a band's reported value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandTreatment {
    /// The reference GVPT2.
    Perturbative,
    /// Local selected VCI with the GVPT2 correction for the other modes.
    Escalated,
}

/// One band's record.
#[derive(Debug, Clone, PartialEq)]
pub struct BandRecord {
    /// Quanta of the band's label.
    pub quanta: Vec<usize>,
    /// The reported value, cm⁻¹.
    pub value: f64,
    /// The reported intensity, km/mol, when a dipole surface was given.
    pub intensity: Option<f64>,
    /// The reference GVPT2 value, cm⁻¹.
    pub reference: f64,
    /// Smallest and largest ensemble values, cm⁻¹.
    pub range: [f64; 2],
    /// `range[1] − range[0]`, cm⁻¹.
    pub spread: f64,
    /// Smallest and largest ensemble intensities, km/mol.
    pub intensity_range: Option<[f64; 2]>,
    /// Weight of the label's state in the reference polyad eigenvector.
    pub mixing: f64,
    /// Where [`Self::value`] comes from.
    pub treatment: BandTreatment,
    /// Why it escalated (empty when it did not).
    pub reasons: Vec<Reason>,
    /// The escalated band's selection error, cm⁻¹: `|ΔE₂(band) − ΔE₂(ground)|`
    /// of the local selected VCI.
    pub residual_error: Option<f64>,
    /// The local modes of the escalation.
    pub local_modes: Vec<usize>,
    /// The local VCI excitation before the GVPT2 correction, cm⁻¹.
    pub local_vci: Option<f64>,
    /// Weight of the band's configuration in the local VCI state.
    pub local_weight: Option<f64>,
}

/// One ensemble member.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    /// A short description of its settings.
    pub label: String,
    /// Whether it produced levels.
    pub succeeded: bool,
}

/// The ensemble and the per-band records.
#[derive(Debug, Clone, PartialEq)]
pub struct Ensemble {
    /// One record per band, fundamentals first.
    pub bands: Vec<BandRecord>,
    /// Every member, in the order run.
    pub members: Vec<Member>,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

struct Values {
    frequencies: Vec<f64>,
    intensities: Option<Vec<f64>>,
}

/// Run the ensemble on `field` (and `dipole`), report every band and escalate
/// the unstable ones.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for empty grids, invalid
///   tolerances or `max_quanta` outside `1..=2`.
/// - The reference GVPT2's errors (the reference must succeed), and those of
///   an escalated band's selected VCI.
/// - [`qemicore_common::QError::Cancelled`] from the context.
#[allow(
    clippy::too_many_lines,
    reason = "the ensemble loop and the per-band records read as one pass over the same targets"
)]
pub fn run(
    ctx: &Ctx,
    field: &QuarticForceField,
    dipole: Option<&DipoleSurface>,
    settings: &Settings,
) -> Result<Ensemble> {
    ctx.check_cancelled()?;
    validate(settings)?;
    let stage = ctx.stage("anharmonic_ensemble");
    let ctx = &*stage;
    let m = field.modes();
    let mut targets = Vec::new();
    for total in 1..=settings.max_quanta {
        compositions(m, total, &mut vec![0; m], 0, &mut targets);
    }
    let reference = resonance::run(ctx, field, &settings.reference)?;
    let reference_values = values(ctx, &reference, dipole, &targets, settings.max_quanta)?;
    let mut collected: Vec<Values> = Vec::new();
    let mut members = Vec::new();
    for k in &settings.martin_grid {
        for dd in &settings.dd_grid {
            for c in &settings.coefficient_grid {
                ctx.check_cancelled()?;
                let member = resonance::Settings {
                    fermi: gvpt2::Settings {
                        two_level_threshold: *k,
                        ..settings.reference.fermi
                    },
                    fermi_coefficient: *c,
                    darling_dennison: Some(DarlingDennison {
                        min_coupling_11: *dd,
                        min_coupling_22: *dd,
                        ..settings.reference.darling_dennison.unwrap_or_default()
                    }),
                    second_order_couplings: settings.reference.second_order_couplings,
                };
                let label = format!(
                    "GVPT2 K12={k} K11=K22={dd} coefficient={}",
                    c.map_or_else(|| "off".to_owned(), |v| v.to_string())
                );
                let outcome = resonance::run(ctx, field, &member)
                    .and_then(|r| values(ctx, &r, dipole, &targets, settings.max_quanta));
                members.push(Member {
                    label,
                    succeeded: outcome.is_ok(),
                });
                if let Ok(v) = outcome {
                    collected.push(v);
                }
            }
        }
    }
    if settings.variants {
        for (label, treatment) in [("VPT2", Treatment::Flag), ("DVPT2", Treatment::Deperturbed)] {
            let member = resonance::Settings {
                fermi: gvpt2::Settings {
                    treatment,
                    ..settings.reference.fermi
                },
                ..settings.reference
            };
            let outcome = resonance::run(ctx, field, &member)
                .and_then(|r| values(ctx, &r, dipole, &targets, settings.max_quanta));
            members.push(Member {
                label: label.to_owned(),
                succeeded: outcome.is_ok(),
            });
            if let Ok(v) = outcome {
                collected.push(v);
            }
        }
        for (label, variant) in [
            ("DCPT2", hdcpt2::Variant::Dcpt2),
            ("HDCPT2", hdcpt2::Variant::Hdcpt2),
        ] {
            let outcome = hdcpt2::run(
                ctx,
                field,
                &hdcpt2::Settings {
                    variant,
                    ..hdcpt2::Settings::default()
                },
            )
            .and_then(|h| {
                targets
                    .iter()
                    .map(|t| h.term_value(t))
                    .collect::<Result<Vec<f64>>>()
            });
            members.push(Member {
                label: label.to_owned(),
                succeeded: outcome.is_ok(),
            });
            if let Ok(frequencies) = outcome {
                collected.push(Values {
                    frequencies,
                    intensities: None,
                });
            }
        }
    }
    let mut bands = Vec::with_capacity(targets.len());
    for (b, quanta) in targets.iter().enumerate() {
        ctx.check_cancelled()?;
        let level = reference.level(ctx, quanta)?;
        let mixing = level.weights.first().copied().unwrap_or(1.0);
        let reference_value = reference_values.frequencies[b];
        let mut low = reference_value;
        let mut high = reference_value;
        let mut intensity_range = reference_values.intensities.as_ref().map(|i| [i[b], i[b]]);
        for v in &collected {
            low = low.min(v.frequencies[b]);
            high = high.max(v.frequencies[b]);
            if let (Some(range), Some(i)) = (intensity_range.as_mut(), v.intensities.as_ref()) {
                range[0] = range[0].min(i[b]);
                range[1] = range[1].max(i[b]);
            }
        }
        let mut reasons = Vec::new();
        if high - low > settings.frequency_tolerance {
            reasons.push(Reason::FrequencySpread);
        }
        if let (Some(range), Some(i)) = (intensity_range, reference_values.intensities.as_ref()) {
            let scale = i[b].abs().max(settings.intensity_floor);
            if (range[1] - range[0]) / scale > settings.intensity_tolerance {
                reasons.push(Reason::IntensitySpread);
            }
        }
        if mixing < settings.min_weight {
            reasons.push(Reason::Mixing);
        }
        let mut record = BandRecord {
            quanta: quanta.clone(),
            value: reference_value,
            intensity: reference_values.intensities.as_ref().map(|i| i[b]),
            reference: reference_value,
            range: [low, high],
            spread: high - low,
            intensity_range,
            mixing,
            treatment: BandTreatment::Perturbative,
            reasons,
            residual_error: None,
            local_modes: Vec::new(),
            local_vci: None,
            local_weight: None,
        };
        if let (Some(escalation), false) = (&settings.escalation, record.reasons.is_empty()) {
            escalate(
                ctx,
                field,
                dipole,
                &settings.reference,
                escalation,
                &level,
                &mut record,
            )?;
        }
        bands.push(record);
    }
    Ok(Ensemble {
        bands,
        members,
        omitted: reference.omitted.clone(),
    })
}

fn validate(settings: &Settings) -> Result<()> {
    if settings.martin_grid.is_empty()
        || settings.dd_grid.is_empty()
        || settings.coefficient_grid.is_empty()
    {
        return Err(invalid(
            "ensemble.grids",
            "every grid needs at least one value",
        ));
    }
    let nonneg = |v: f64| v.is_finite() && v >= 0.0;
    if !settings
        .martin_grid
        .iter()
        .chain(&settings.dd_grid)
        .all(|v| nonneg(*v))
        || settings
            .coefficient_grid
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid(
            "ensemble.grids",
            "thresholds must be finite and non-negative, coefficients positive",
        ));
    }
    if !(1..=2).contains(&settings.max_quanta) {
        return Err(invalid("ensemble.max_quanta", "expected 1 or 2"));
    }
    for (name, value) in [
        ("ensemble.frequency_tolerance", settings.frequency_tolerance),
        ("ensemble.intensity_tolerance", settings.intensity_tolerance),
        ("ensemble.intensity_floor", settings.intensity_floor),
        ("ensemble.min_weight", settings.min_weight),
    ] {
        if !nonneg(value) {
            return Err(invalid(name, "expected a non-negative finite value"));
        }
    }
    if let Some(e) = &settings.escalation
        && (e.max_modes == 0 || e.levels < watson::MIN_LEVELS || e.levels > watson::MAX_LEVELS)
    {
        return Err(invalid(
            "ensemble.escalation",
            "expected at least one local mode and a level count the Watson operator accepts",
        ));
    }
    Ok(())
}

/// Frequencies (and intensities) of every target band under one member.
fn values(
    ctx: &Ctx,
    levels: &Resonances,
    dipole: Option<&DipoleSurface>,
    targets: &[Vec<usize>],
    max_quanta: usize,
) -> Result<Values> {
    let frequencies = targets
        .iter()
        .map(|t| levels.level(ctx, t).map(|l| l.energy))
        .collect::<Result<Vec<f64>>>()?;
    let intensities = match dipole {
        Some(d) => {
            let spectrum = intensity::run(
                ctx,
                d,
                levels,
                &intensity::Settings {
                    max_quanta,
                    ..intensity::Settings::default()
                },
            )?;
            Some(
                targets
                    .iter()
                    .map(|t| spectrum.band(t).map_or(0.0, |b| b.intensity))
                    .collect(),
            )
        }
        None => None,
    };
    Ok(Values {
        frequencies,
        intensities,
    })
}

/// Local selected VCI for one band.
fn escalate(
    ctx: &Ctx,
    field: &QuarticForceField,
    dipole: Option<&DipoleSurface>,
    reference: &resonance::Settings,
    escalation: &Escalation,
    level: &resonance::Level,
    record: &mut BandRecord,
) -> Result<()> {
    let m = field.modes();
    let w = field.harmonic();
    // The band's own excited modes first, so that the cut to `max_modes`
    // below never drops them (the target would otherwise lose quanta and
    // name another state, down to the vibrationless one).
    let own: Vec<usize> = (0..m).filter(|i| record.quanta[*i] > 0).collect();
    let mut local: Vec<usize> = own.clone();
    local.extend((0..m).filter(|i| !own.contains(i) && level.polyad.iter().any(|s| s[*i] > 0)));
    let mut couplers: Vec<(f64, usize)> = (0..m)
        .filter(|t| !local.contains(t))
        .map(|t| {
            let strength = local
                .iter()
                .map(|i| field.cubic(*i, *i, t).abs() / w[t])
                .fold(0.0_f64, f64::max);
            (strength, t)
        })
        .filter(|(s, _)| *s >= escalation.min_coupling)
        .collect();
    couplers.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, t) in couplers.into_iter().take(escalation.couplers) {
        if local.len() >= escalation.max_modes {
            break;
        }
        local.push(t);
    }
    local.truncate(escalation.max_modes.max(own.len()));
    local.sort_unstable();
    let sub = field.restricted(&local)?;
    let target: Vec<usize> = local.iter().map(|i| record.quanta[*i]).collect();
    let levels_needed = target.iter().copied().max().unwrap_or(0) + 2;
    let levels = vec![escalation.levels.max(levels_needed).min(watson::MAX_LEVELS); local.len()];
    let hamiltonian = watson::from_force_field(&sub, &levels)?;
    let vci = selected_vci::run(
        ctx,
        &hamiltonian,
        &selected_vci::Settings {
            targets: vec![target.clone()],
            ..escalation.vci.clone()
        },
    )?;
    let Some((state, weight)) = vci.best_overlap(&target) else {
        return Ok(());
    };
    let local_reference = resonance::run(ctx, &sub, reference)?;
    let local_gvpt2 = local_reference.level(ctx, &target)?.energy;
    let excitation = vci.states[state].excitation;
    record.value = excitation + (record.reference - local_gvpt2);
    record.local_vci = Some(excitation);
    record.local_weight = Some(weight);
    record.residual_error = Some((vci.states[state].corrected_excitation - excitation).abs());
    record.treatment = BandTreatment::Escalated;
    record.local_modes.clone_from(&local);
    if let Some(d) = dipole {
        let local_dipole = d.restricted(&local)?;
        record.intensity = Some(vci.intensities(&local_dipole)?[state]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strongly mixed Fermi dyad escalates on its mixing, and a local-mode
    /// ceiling below the polyad's mode count keeps the band's own mode: the
    /// local VCI targets `ν_1`, not the vibrationless state the lower-indexed
    /// overtone partner would leave.
    #[test]
    fn escalation_keeps_the_band_s_own_modes_under_the_mode_ceiling() {
        let ctx = Ctx::new();
        let field = QuarticForceField::new(
            &[1000.0, 2010.0, 1450.0],
            &[([0, 0, 1], 40.0), ([0, 1, 2], 25.0), ([1, 1, 1], -90.0)],
            &[([0, 0, 0, 0], 20.0), ([1, 1, 1, 1], 30.0)],
        )
        .unwrap();
        let settings = Settings {
            martin_grid: vec![1.0],
            dd_grid: vec![10.0],
            coefficient_grid: vec![None],
            variants: false,
            escalation: Some(Escalation {
                couplers: 0,
                max_modes: 1,
                ..Escalation::default()
            }),
            ..Settings::default()
        };
        let report = run(&ctx, &field, None, &settings).unwrap();
        let band = report.bands.iter().find(|b| b.quanta == [0, 1, 0]).unwrap();
        assert!(band.reasons.contains(&Reason::Mixing), "{band:?}");
        assert_eq!(band.treatment, BandTreatment::Escalated);
        assert_eq!(band.local_modes, vec![1]);
        // One mode alone: the local VCI is the anharmonic oscillator's
        // fundamental, far above zero.
        assert!(band.local_vci.unwrap() > 1900.0, "{band:?}");
    }
}
