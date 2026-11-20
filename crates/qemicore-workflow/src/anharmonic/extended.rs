//! The opt-in anharmonic controls beyond VPT2, GVPT2 and VCI: intensities,
//! the full resonance treatment, threshold-free levels, selected VCI, the
//! resonance ensemble, hybrid-level force fields and mode partitions.
//!
//! The methods live in `qemicore_opt::anharmonic`, each with its own card;
//! this module resolves `engine.anharmonic`'s newer members against the
//! methods' defaults, writes them back, decides which geometries the force
//! field visits, and copies what the methods return into the result's
//! sub-blocks.
//!
//! # Where the force field comes from
//!
//! - **Nothing new asked:** [`force_field::run`] on the analytic gradient,
//!   exactly as before (bit for bit, and the same identity).
//! - **Intensities:** the full stencil of [`displacements`], each point
//!   carrying the SCF dipole of the same SCF as its gradient (nuclear term
//!   included, about the coordinate origin, which no displacement moves), and
//!   [`displacements::assemble`] turns them into the constants and the dipole
//!   surface. The constants are the same formulas in the same order.
//! - **Partition:** [`partition::run`] evaluates the primary stencil, picks
//!   the auxiliaries (given, or by threshold from the primary constants) and
//!   evaluates only their singles; no other geometry is visited.
//! - **Hybrid:** the full stencil at the lower level, at that level's own
//!   stationary geometry and normal modes, then [`hybrid::run`] carries its
//!   cubic and quartic constants (and dipole derivatives) onto the job's
//!   modes after the Duschinsky gate.
//!
//! # Error estimates
//!
//! The selected VCI's Epstein–Nesbet correction is each state's error
//! estimate and is reported on the state; the ensemble's spread is a
//! model-form sensitivity and is reported on the band. Neither enters the
//! result's energy budget, which is the electronic energy's.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::anharmonic::{
    AnharmonicBandInfo, AnharmonicIntensityInfo, AnharmonicIntensitySpec, AnharmonicResonanceSpec,
    DarlingDennisonInfo, DarlingDennisonSpec, EnsembleBandInfo, EnsembleEscalationSpec,
    EnsembleInfo, FermiCandidateInfo, HybridInfo, HybridLevelSpec, ModePartitionSpec,
    ModeStrengthInfo, PartitionInfo, ReplacedTermInfo, ResonanceEnsembleSpec,
    ResonanceTreatmentInfo, SelectedVciInfo, SelectedVciSpec, SelectedVciStateInfo,
    ThresholdFreeInfo, ThresholdFreeSpec,
};
use qemicore_common::schema::job::{AnharmonicSpec, JobSpec};
use qemicore_common::schema::result::{Gvpt2Candidate, Gvpt2Level, VciContribution};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::dipole::DipoleSurface;
use qemicore_opt::anharmonic::displacements::{self, Plan, Point};
use qemicore_opt::anharmonic::force_field::{self, ForceField, QuarticForceField};
use qemicore_opt::anharmonic::resonance::{self, DarlingDennison, DdKind, Resonances};
use qemicore_opt::anharmonic::{
    OmittedTerm, duschinsky, ensemble, gvpt2, hdcpt2, hybrid, intensity, partition, selected_vci,
    watson,
};
use qemicore_opt::vibrations::Vibrations;

use super::{invalid, kind_name, refuse, treatment_name};

/// The resonance-treatment presets.
const PRESETS: [&str; 2] = ["none", "literature"];

/// Most states a selected VCI may be asked to report.
const MAX_SELECTED_STATES: u32 = 4096;

/// The newer controls of an anharmonic job, resolved. Every member absent is
/// the job as it ran before they existed.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Extended {
    /// Largest total quanta of an anharmonic IR band; presence asks for the
    /// dipoles.
    pub(crate) intensities: Option<usize>,
    /// The additions of the full resonance treatment.
    pub(crate) resonances: Option<Additions>,
    /// The threshold-free scheme.
    pub(crate) threshold_free: Option<hdcpt2::Settings>,
    /// The selected VCI.
    pub(crate) selected_vci: Option<selected_vci::Settings>,
    /// The ensemble; its reference is set from the resonance controls.
    pub(crate) ensemble: Option<ensemble::Settings>,
    /// The lower level of a hybrid force field.
    pub(crate) hybrid: Option<HybridLevel>,
    /// The mode partition.
    pub(crate) partition: Option<PartitionControls>,
}

/// The intensity-oriented additions to GVPT2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Additions {
    /// The Fermi coefficient threshold.
    pub(crate) fermi_coefficient: Option<f64>,
    /// Darling–Dennison detection.
    pub(crate) darling_dennison: Option<DarlingDennison>,
    /// Second-order couplings throughout the polyads.
    pub(crate) second_order_couplings: bool,
}

/// The lower level of a hybrid force field.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HybridLevel {
    /// Its method.
    pub(crate) method: String,
    /// Its functional; empty for Hartree–Fock.
    pub(crate) functional: String,
    /// Its basis set.
    pub(crate) basis: String,
    /// Its own stationary geometry, when given.
    pub(crate) geom: Option<String>,
    /// The Duschinsky gate.
    pub(crate) settings: hybrid::Settings,
}

/// A mode partition.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PartitionControls {
    /// Primary modes, ascending.
    pub(crate) primary: Vec<usize>,
    /// How the auxiliaries are chosen.
    pub(crate) auxiliary: partition::Auxiliary,
}

impl Extended {
    /// Whether the force field must carry a dipole at every point.
    pub(crate) fn wants_dipoles(&self) -> bool {
        self.intensities.is_some()
    }
}

fn positive(member: &str, value: f64, what: &str) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(
            member,
            format!("expected a positive finite {what}; got {value:e}"),
        ))
    }
}

fn nonnegative(member: &str, value: f64, what: &str) -> Result<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(invalid(
            member,
            format!("expected a nonnegative finite {what}; got {value:e}"),
        ))
    }
}

fn unit(member: &str, value: f64) -> Result<f64> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(invalid(
            member,
            format!("expected a squared overlap between 0 and 1; got {value:e}"),
        ))
    }
}

fn whole(member: &str, value: u32, least: u32, most: u32) -> Result<usize> {
    if (least..=most).contains(&value) {
        Ok(value as usize)
    } else {
        Err(invalid(
            member,
            format!("expected a count between {least} and {most}; got {value}"),
        ))
    }
}

fn narrowed(n: usize) -> Option<u32> {
    u32::try_from(n).ok()
}

/// Resolve the newer members of `engine.anharmonic`.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member for a value out of range, an
/// unknown spelling or two members that exclude each other, and
/// [`QError::Unsupported`] for combinations the job layer does not run.
pub(crate) fn resolve(spec: &JobSpec, block: &AnharmonicSpec) -> Result<Extended> {
    let resolved = Extended {
        intensities: block
            .intensities
            .as_ref()
            .map(|i| {
                i.max_quanta.map_or(Ok(intensity::DEFAULT_MAX_QUANTA), |q| {
                    whole(
                        ".intensities.max_quanta",
                        q,
                        1,
                        u32::try_from(intensity::MAX_QUANTA).unwrap_or(u32::MAX),
                    )
                })
            })
            .transpose()?,
        resonances: block.resonances.as_ref().map(additions).transpose()?,
        threshold_free: block
            .threshold_free
            .as_ref()
            .map(threshold_free)
            .transpose()?,
        selected_vci: block.selected_vci.as_ref().map(selected).transpose()?,
        ensemble: block.ensemble.as_ref().map(ensemble_settings).transpose()?,
        hybrid: block
            .hybrid
            .as_ref()
            .map(|h| hybrid_level(spec, h))
            .transpose()?,
        partition: block
            .partition
            .as_ref()
            .map(partition_controls)
            .transpose()?,
    };
    if resolved.partition.is_some() {
        if block.four_mode_quartic == Some(true) {
            return Err(invalid(
                ".partition",
                "a mode partition displaces singles and pairs only; the four-mode quartic \
                 constants need three-mode corners. Drop four_mode_quartic or the partition"
                    .into(),
            ));
        }
        if resolved.hybrid.is_some() {
            return Err(refuse(
                "a mode-partitioned hybrid-level force field (engine.anharmonic.partition with \
                 engine.anharmonic.hybrid)"
                    .into(),
                "the lower level's partition would be chosen on its own modes, which the \
                 Duschinsky mapping may permute; run either the partition or the hybrid field",
            ));
        }
    }
    if resolved.hybrid.is_some() && block.four_mode_quartic == Some(true) {
        return Err(refuse(
            "four-mode quartic constants in a hybrid-level force field".into(),
            "the hybrid transfer carries semi-diagonal constants mode by mode; constants with \
             four distinct indices are not transferred. Drop four_mode_quartic",
        ));
    }
    Ok(resolved)
}

fn additions(block: &AnharmonicResonanceSpec) -> Result<Additions> {
    let base = match block
        .preset
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("none") => resonance::Settings::default(),
        Some("literature") => resonance::Settings::literature(),
        Some(other) => {
            return Err(invalid(
                ".resonances.preset",
                format!("expected one of {}; got {other:?}", PRESETS.join(", ")),
            ));
        }
    };
    let fermi_coefficient = match block.fermi_coefficient {
        Some(c) => Some(positive(
            ".resonances.fermi_coefficient",
            c,
            "coefficient threshold",
        )?),
        None => base.fermi_coefficient,
    };
    let darling_dennison = match block.darling_dennison.as_ref() {
        Some(dd) => Some(darling_dennison(dd)?),
        None => base.darling_dennison,
    };
    Ok(Additions {
        fermi_coefficient,
        darling_dennison,
        second_order_couplings: block
            .second_order_couplings
            .unwrap_or(base.second_order_couplings),
    })
}

fn darling_dennison(block: &DarlingDennisonSpec) -> Result<DarlingDennison> {
    let defaults = DarlingDennison::default();
    let member = |name: &str| format!(".resonances.darling_dennison.{name}");
    Ok(DarlingDennison {
        max_detuning_11: block
            .max_detuning_11
            .map(|v| positive(&member("max_detuning_11"), v, "window in cm^-1"))
            .transpose()?
            .unwrap_or(defaults.max_detuning_11),
        min_coupling_11: block
            .min_coupling_11
            .map(|v| nonnegative(&member("min_coupling_11"), v, "coupling in cm^-1"))
            .transpose()?
            .unwrap_or(defaults.min_coupling_11),
        min_weighted_11: block
            .min_weighted_11
            .map(|v| positive(&member("min_weighted_11"), v, "threshold in cm"))
            .transpose()?,
        coefficient_11: block
            .coefficient_11
            .map(|v| positive(&member("coefficient_11"), v, "coefficient threshold"))
            .transpose()?,
        max_detuning_22: block
            .max_detuning_22
            .map(|v| positive(&member("max_detuning_22"), v, "window in cm^-1"))
            .transpose()?
            .unwrap_or(defaults.max_detuning_22),
        min_coupling_22: block
            .min_coupling_22
            .map(|v| nonnegative(&member("min_coupling_22"), v, "coupling in cm^-1"))
            .transpose()?
            .unwrap_or(defaults.min_coupling_22),
    })
}

fn threshold_free(block: &ThresholdFreeSpec) -> Result<hdcpt2::Settings> {
    let variant = match block
        .variant
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        None | Some("hdcpt2") => hdcpt2::Variant::Hdcpt2,
        Some("dcpt2") => hdcpt2::Variant::Dcpt2,
        Some(other) => {
            return Err(invalid(
                ".threshold_free.variant",
                format!("expected hdcpt2 or dcpt2; got {other:?}"),
            ));
        }
    };
    if variant == hdcpt2::Variant::Dcpt2 {
        for (name, present) in [
            (".threshold_free.alpha", block.alpha.is_some()),
            (".threshold_free.beta", block.beta.is_some()),
        ] {
            if present {
                return Err(invalid(
                    name,
                    "read by the HDCPT2 switch and not by DCPT2, which replaces every term; \
                     drop it"
                        .into(),
                ));
            }
        }
    }
    let alpha = block
        .alpha
        .map(|a| positive(".threshold_free.alpha", a, "switch steepness in cm^2"))
        .transpose()?
        .unwrap_or(hdcpt2::DEFAULT_ALPHA);
    let beta = match block.beta {
        Some(b) if b.is_finite() => b,
        Some(b) => {
            return Err(invalid(
                ".threshold_free.beta",
                format!("expected a finite switch position in cm^-2; got {b:e}"),
            ));
        }
        None => hdcpt2::DEFAULT_BETA,
    };
    Ok(hdcpt2::Settings {
        variant,
        alpha,
        beta,
    })
}

fn selected(block: &SelectedVciSpec) -> Result<selected_vci::Settings> {
    let mut settings = selected_vci::Settings::default();
    if let Some(states) = block.states {
        settings.states = whole(".selected_vci.states", states, 1, MAX_SELECTED_STATES)?;
    }
    if let Some(e1) = block.selection_threshold {
        settings.selection_threshold = positive(
            ".selected_vci.selection_threshold",
            e1,
            "threshold in cm^-1",
        )?;
    }
    if let Some(e2) = block.pt2_threshold {
        settings.pt2_threshold = positive(".selected_vci.pt2_threshold", e2, "threshold in cm^-1")?;
    }
    if settings.pt2_threshold > settings.selection_threshold {
        return Err(invalid(
            ".selected_vci.pt2_threshold",
            format!(
                "the perturber threshold {} cm^-1 must not exceed the selection threshold {} \
                 cm^-1",
                settings.pt2_threshold, settings.selection_threshold
            ),
        ));
    }
    if let Some(n) = block.max_configurations {
        settings.max_configurations = whole(
            ".selected_vci.max_configurations",
            n,
            1,
            u32::try_from(selected_vci::DEFAULT_MAX_CONFIGURATIONS).unwrap_or(u32::MAX),
        )?;
    }
    if let Some(n) = block.max_iterations {
        settings.max_iterations = whole(".selected_vci.max_iterations", n, 1, 10_000)?;
    }
    settings.symmetry_tolerance = block
        .symmetry_tolerance
        .map(|t| positive(".selected_vci.symmetry_tolerance", t, "tolerance in cm^-1"))
        .transpose()?;
    Ok(settings)
}

fn grid(member: &str, values: &[f64]) -> Result<Vec<f64>> {
    if values.is_empty() || values.len() > 64 {
        return Err(invalid(
            member,
            format!("expected 1 to 64 values; got {}", values.len()),
        ));
    }
    values
        .iter()
        .map(|v| nonnegative(member, *v, "threshold"))
        .collect()
}

fn ensemble_settings(block: &ResonanceEnsembleSpec) -> Result<ensemble::Settings> {
    let mut settings = ensemble::Settings::default();
    if let Some(values) = block.martin_grid.as_deref() {
        settings.martin_grid = grid(".ensemble.martin_grid", values)?;
    }
    if let Some(values) = block.dd_grid.as_deref() {
        settings.dd_grid = grid(".ensemble.dd_grid", values)?;
    }
    if let Some(values) = block.coefficient_grid.as_deref() {
        if values.is_empty() || values.len() > 64 {
            return Err(invalid(
                ".ensemble.coefficient_grid",
                format!("expected 1 to 64 values; got {}", values.len()),
            ));
        }
        settings.coefficient_grid = values
            .iter()
            .map(|v| {
                v.map(|c| positive(".ensemble.coefficient_grid", c, "coefficient"))
                    .transpose()
            })
            .collect::<Result<_>>()?;
    }
    if let Some(variants) = block.variants {
        settings.variants = variants;
    }
    if let Some(q) = block.max_quanta {
        settings.max_quanta = whole(".ensemble.max_quanta", q, 1, 2)?;
    }
    for (name, given, target) in [
        (
            ".ensemble.frequency_tolerance",
            block.frequency_tolerance,
            &mut settings.frequency_tolerance,
        ),
        (
            ".ensemble.intensity_tolerance",
            block.intensity_tolerance,
            &mut settings.intensity_tolerance,
        ),
        (
            ".ensemble.intensity_floor",
            block.intensity_floor,
            &mut settings.intensity_floor,
        ),
    ] {
        if let Some(value) = given {
            *target = nonnegative(name, value, "value")?;
        }
    }
    if let Some(weight) = block.min_weight {
        settings.min_weight = unit(".ensemble.min_weight", weight)?;
    }
    if let Some(escalation) = block.escalation.as_ref() {
        settings.escalation = escalation_settings(escalation)?;
    }
    Ok(settings)
}

fn escalation_settings(block: &EnsembleEscalationSpec) -> Result<Option<ensemble::Escalation>> {
    if block.enabled == Some(false) {
        for (name, present) in [
            ("couplers", block.couplers.is_some()),
            ("min_coupling", block.min_coupling.is_some()),
            ("max_modes", block.max_modes.is_some()),
            ("levels", block.levels.is_some()),
            ("selection_threshold", block.selection_threshold.is_some()),
            ("pt2_threshold", block.pt2_threshold.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &format!(".ensemble.escalation.{name}"),
                    "read by an enabled escalation; enabled is false. Drop it".into(),
                ));
            }
        }
        return Ok(None);
    }
    let mut e = ensemble::Escalation::default();
    if let Some(n) = block.couplers {
        e.couplers = whole(
            ".ensemble.escalation.couplers",
            n,
            0,
            u32::try_from(qemicore_opt::anharmonic::MAX_MODES).unwrap_or(u32::MAX),
        )?;
    }
    if let Some(c) = block.min_coupling {
        e.min_coupling = nonnegative(".ensemble.escalation.min_coupling", c, "strength")?;
    }
    if let Some(n) = block.max_modes {
        e.max_modes = whole(
            ".ensemble.escalation.max_modes",
            n,
            1,
            u32::try_from(qemicore_opt::anharmonic::MAX_MODES).unwrap_or(u32::MAX),
        )?;
    }
    if let Some(n) = block.levels {
        e.levels = whole(
            ".ensemble.escalation.levels",
            n,
            u32::try_from(watson::MIN_LEVELS).unwrap_or(2),
            u32::try_from(watson::MAX_LEVELS).unwrap_or(u32::MAX),
        )?;
    }
    if let Some(t) = block.selection_threshold {
        e.vci.selection_threshold = positive(
            ".ensemble.escalation.selection_threshold",
            t,
            "threshold in cm^-1",
        )?;
    }
    if let Some(t) = block.pt2_threshold {
        e.vci.pt2_threshold = positive(
            ".ensemble.escalation.pt2_threshold",
            t,
            "threshold in cm^-1",
        )?;
    }
    if e.vci.pt2_threshold > e.vci.selection_threshold {
        return Err(invalid(
            ".ensemble.escalation.pt2_threshold",
            "the perturber threshold must not exceed the selection threshold".into(),
        ));
    }
    Ok(Some(e))
}

fn hybrid_level(spec: &JobSpec, block: &HybridLevelSpec) -> Result<HybridLevel> {
    let method = block
        .method
        .clone()
        .unwrap_or_else(|| spec.method.method.clone());
    let functional = block
        .functional
        .clone()
        .unwrap_or_else(|| spec.method.functional.clone());
    let basis = block
        .basis
        .clone()
        .unwrap_or_else(|| spec.method.basis.clone());
    let same = |a: &str, b: &str| a.trim().eq_ignore_ascii_case(b.trim());
    if same(&method, &spec.method.method)
        && same(&functional, &spec.method.functional)
        && same(&basis, &spec.method.basis)
    {
        return Err(invalid(
            ".hybrid",
            format!(
                "the lower level is the job's own ({method}/{}{basis}); name a different method, \
                 functional or basis for the cubic and quartic constants",
                if functional.is_empty() {
                    String::new()
                } else {
                    format!("{functional}/")
                }
            ),
        ));
    }
    if basis.contains('[') {
        return Err(invalid(
            ".hybrid.basis",
            format!("the lower level differences a gradient; name one basis set, not {basis}"),
        ));
    }
    let defaults = hybrid::Settings::default();
    let warn_overlap = block
        .warn_overlap
        .map(|v| unit(".hybrid.warn_overlap", v))
        .transpose()?
        .unwrap_or(defaults.warn_overlap);
    let min_overlap = block
        .min_overlap
        .map(|v| unit(".hybrid.min_overlap", v))
        .transpose()?
        .unwrap_or(defaults.min_overlap);
    if min_overlap > warn_overlap {
        return Err(invalid(
            ".hybrid.min_overlap",
            format!(
                "the refusal overlap {min_overlap} must not exceed the warning overlap \
                 {warn_overlap}"
            ),
        ));
    }
    Ok(HybridLevel {
        method,
        functional,
        basis,
        geom: block.geom.clone(),
        settings: hybrid::Settings {
            warn_overlap,
            min_overlap,
            rescale: block.rescale.unwrap_or(defaults.rescale),
            ..defaults
        },
    })
}

fn partition_controls(block: &ModePartitionSpec) -> Result<PartitionControls> {
    let indices = |values: &[u32]| -> Vec<usize> {
        let mut out: Vec<usize> = values.iter().map(|v| *v as usize).collect();
        out.sort_unstable();
        out
    };
    let primary = indices(&block.primary);
    if primary.is_empty() {
        return Err(invalid(
            ".partition.primary",
            "expected at least one primary mode".into(),
        ));
    }
    if primary.windows(2).any(|w| w[0] == w[1]) {
        return Err(invalid(
            ".partition.primary",
            "a mode is listed twice".into(),
        ));
    }
    let auxiliary = match (block.auxiliary.as_deref(), block.auxiliary_threshold) {
        (Some(_), Some(_)) => {
            return Err(invalid(
                ".partition.auxiliary_threshold",
                "chooses the auxiliaries automatically; auxiliary lists them. Give one".into(),
            ));
        }
        (Some(list), None) => {
            let list = indices(list);
            if list.windows(2).any(|w| w[0] == w[1]) || list.iter().any(|m| primary.contains(m)) {
                return Err(invalid(
                    ".partition.auxiliary",
                    "auxiliary modes must be distinct and not primary".into(),
                ));
            }
            partition::Auxiliary::Given(list)
        }
        (None, threshold) => partition::Auxiliary::Automatic(
            threshold
                .map(|t| nonnegative(".partition.auxiliary_threshold", t, "strength"))
                .transpose()?
                .unwrap_or(partition::DEFAULT_AUXILIARY_THRESHOLD),
        ),
    };
    Ok(PartitionControls { primary, auxiliary })
}

/// Write the newer controls back, every default spelled out.
pub(crate) fn canonical(resolved: &Extended, block: &mut AnharmonicSpec) {
    block.intensities = resolved.intensities.map(|q| AnharmonicIntensitySpec {
        max_quanta: narrowed(q),
    });
    block.resonances = resolved.resonances.map(|a| AnharmonicResonanceSpec {
        preset: None,
        fermi_coefficient: a.fermi_coefficient,
        darling_dennison: a.darling_dennison.map(|dd| DarlingDennisonSpec {
            max_detuning_11: Some(dd.max_detuning_11),
            min_coupling_11: Some(dd.min_coupling_11),
            min_weighted_11: dd.min_weighted_11,
            coefficient_11: dd.coefficient_11,
            max_detuning_22: Some(dd.max_detuning_22),
            min_coupling_22: Some(dd.min_coupling_22),
        }),
        second_order_couplings: Some(a.second_order_couplings),
    });
    block.threshold_free = resolved.threshold_free.map(|s| ThresholdFreeSpec {
        variant: Some(variant_name(s.variant).to_owned()),
        alpha: (s.variant == hdcpt2::Variant::Hdcpt2).then_some(s.alpha),
        beta: (s.variant == hdcpt2::Variant::Hdcpt2).then_some(s.beta),
    });
    block.selected_vci = resolved.selected_vci.as_ref().map(|s| SelectedVciSpec {
        states: narrowed(s.states),
        selection_threshold: Some(s.selection_threshold),
        pt2_threshold: Some(s.pt2_threshold),
        max_configurations: narrowed(s.max_configurations),
        max_iterations: narrowed(s.max_iterations),
        symmetry_tolerance: s.symmetry_tolerance,
    });
    block.ensemble = resolved.ensemble.as_ref().map(|s| ResonanceEnsembleSpec {
        martin_grid: Some(s.martin_grid.clone()),
        dd_grid: Some(s.dd_grid.clone()),
        coefficient_grid: Some(s.coefficient_grid.clone()),
        variants: Some(s.variants),
        max_quanta: narrowed(s.max_quanta),
        frequency_tolerance: Some(s.frequency_tolerance),
        intensity_tolerance: Some(s.intensity_tolerance),
        intensity_floor: Some(s.intensity_floor),
        min_weight: Some(s.min_weight),
        escalation: Some(match s.escalation.as_ref() {
            None => EnsembleEscalationSpec {
                enabled: Some(false),
                ..EnsembleEscalationSpec::default()
            },
            Some(e) => EnsembleEscalationSpec {
                enabled: Some(true),
                couplers: narrowed(e.couplers),
                min_coupling: Some(e.min_coupling),
                max_modes: narrowed(e.max_modes),
                levels: narrowed(e.levels),
                selection_threshold: Some(e.vci.selection_threshold),
                pt2_threshold: Some(e.vci.pt2_threshold),
            },
        }),
    });
    block.hybrid = resolved.hybrid.as_ref().map(|h| HybridLevelSpec {
        method: Some(h.method.clone()),
        functional: Some(h.functional.clone()),
        basis: Some(h.basis.clone()),
        geom: h.geom.clone(),
        warn_overlap: Some(h.settings.warn_overlap),
        min_overlap: Some(h.settings.min_overlap),
        rescale: Some(h.settings.rescale),
    });
    block.partition = resolved.partition.as_ref().map(|p| ModePartitionSpec {
        primary: p.primary.iter().filter_map(|m| narrowed(*m)).collect(),
        auxiliary: match &p.auxiliary {
            partition::Auxiliary::Given(list) => {
                Some(list.iter().filter_map(|m| narrowed(*m)).collect())
            }
            partition::Auxiliary::Automatic(_) => None,
        },
        auxiliary_threshold: match &p.auxiliary {
            partition::Auxiliary::Given(_) => None,
            partition::Auxiliary::Automatic(t) => Some(*t),
        },
    });
}

/// The structure's refusals for the newer controls: partition indices out of
/// range.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member.
pub(crate) fn admit(resolved: &Extended, modes: usize) -> Result<()> {
    if let Some(p) = resolved.partition.as_ref() {
        let given = match &p.auxiliary {
            partition::Auxiliary::Given(list) => list.as_slice(),
            partition::Auxiliary::Automatic(_) => &[],
        };
        if let Some(m) = p.primary.iter().chain(given).find(|m| **m >= modes) {
            return Err(invalid(
                ".partition",
                format!(
                    "mode {m} is out of range: this molecule has {modes} vibrational modes, \
                     numbered from 0 in ascending wavenumber"
                ),
            ));
        }
    }
    Ok(())
}

/// The lower level's own document: the job's, with the level replaced and
/// asking for a gradient, so the ordinary resolver settles its SCF settings.
pub(crate) fn low_spec(spec: &JobSpec, level: &HybridLevel) -> JobSpec {
    let mut low = spec.clone();
    low.task.prop = "gradient".into();
    low.engine.anharmonic = None;
    low.engine.hessian_step = None;
    low.method.method.clone_from(&level.method);
    low.method.functional.clone_from(&level.functional);
    low.method.basis.clone_from(&level.basis);
    if let Some(geom) = level.geom.as_ref() {
        low.mol.geom.clone_from(geom);
        low.mol.format = None;
    }
    low
}

/// The refusals of the lower level, from the documents alone: it must be a
/// level with an analytic gradient, resolve as an ordinary job, and (when
/// given) its geometry must list the job's atoms in the job's order.
///
/// # Errors
/// [`QError::Unsupported`] for a numerical-gradient level, and whatever the
/// resolver refuses about the lower level's document, with the member named.
pub(crate) fn validate_hybrid(spec: &JobSpec, level: &HybridLevel) -> Result<()> {
    let low = low_spec(spec, level);
    if !crate::settings::uses_analytic_gradient(&low) {
        return Err(refuse(
            format!(
                "a hybrid-level force field whose lower level ({}{}/{}) has no analytic gradient",
                level.method,
                if level.functional.is_empty() {
                    String::new()
                } else {
                    format!("/{}", level.functional)
                },
                level.basis
            ),
            super::GRADIENT_HINT,
        ));
    }
    crate::settings::resolve(&low).map_err(|error| QError::InvalidInput {
        field: "engine.anharmonic.hybrid".into(),
        message: format!("the lower level does not resolve as a job: {error}"),
    })?;
    if level.geom.is_some() {
        let ours = crate::settings::molecule_of(spec)?;
        let theirs = crate::settings::molecule_of(&low)?;
        let elements = |m: &Molecule| m.atoms.iter().map(|a| a.z).collect::<Vec<_>>();
        if elements(&ours) != elements(&theirs) {
            return Err(invalid(
                ".hybrid.geom",
                "the lower level's geometry must list the job's atoms in the job's order".into(),
            ));
        }
    }
    Ok(())
}

/// The lower level of a hybrid force field, as the run hands it over: its
/// stationary geometry, its normal modes and its evaluator.
pub(crate) struct LowLevel<'a> {
    /// The lower level's stationary geometry.
    pub(crate) molecule: &'a Molecule,
    /// Its normal modes.
    pub(crate) vibrations: &'a Vibrations,
    /// Energy, gradient and (when intensities are asked) dipole at a geometry.
    pub(crate) point: &'a (dyn Fn(&Ctx, &Molecule) -> Result<Point> + Sync),
}

/// The force field a job's methods run on, and what came with it.
pub(crate) struct Sourced {
    /// The constants and their finite-difference measures.
    pub(crate) field: ForceField,
    /// The dipole surface, when the points carried dipoles.
    pub(crate) dipole: Option<DipoleSurface>,
    /// Largest spread between routes to one dipole derivative.
    pub(crate) dipole_asymmetry: f64,
    /// The hybrid combination's evidence.
    pub(crate) hybrid: Option<HybridInfo>,
    /// The partition, before its fundamentals are known.
    pub(crate) partition: Option<partition::Partitioned>,
}

/// Evaluate the force field the controls ask for.
///
/// # Errors
/// Whatever [`force_field::run`], [`displacements::run`],
/// [`partition::run`] and [`hybrid::run`] return.
pub(crate) fn force_field<F>(
    ctx: &Ctx,
    mol: &Molecule,
    vibrations: &Vibrations,
    settings: &force_field::Settings,
    resolved: &super::Controls,
    point: &F,
    low: Option<LowLevel<'_>>,
) -> Result<Sourced>
where
    F: Fn(&Ctx, &Molecule) -> Result<Point> + Sync,
{
    let extended = &resolved.extended;
    if let (Some(level), Some(low)) = (extended.hybrid.as_ref(), low) {
        let plan = Plan::full(
            low.vibrations.normal_modes.len(),
            settings.step,
            settings.four_mode_quartic,
        )?;
        let assembled = displacements::run(
            ctx,
            low.molecule,
            low.vibrations,
            settings,
            &plan,
            low.point,
        )?;
        let combined = hybrid::run(
            ctx,
            &duschinsky::State {
                molecule: mol,
                vibrations,
            },
            &duschinsky::State {
                molecule: low.molecule,
                vibrations: low.vibrations,
            },
            &assembled.field.constants,
            assembled.dipole.as_ref(),
            &level.settings,
        )?;
        let info = HybridInfo {
            method: level.method.clone(),
            functional: level.functional.clone(),
            basis: level.basis.clone(),
            low_harmonic: assembled.field.constants.harmonic().to_vec(),
            low_gradient_evaluations: assembled.field.evaluations,
            mapping: combined.mapping.clone(),
            signs: combined.signs.clone(),
            overlaps: combined.overlaps.clone(),
            frequency_shifts: combined.frequency_shifts.clone(),
            orthogonality_defect: combined.orthogonality_defect,
            rescale: level.settings.rescale,
            warnings: combined.warnings.clone(),
        };
        let mut field = assembled.field;
        field.constants = combined.field;
        return Ok(Sourced {
            field,
            dipole: combined.dipole,
            dipole_asymmetry: assembled.dipole_asymmetry,
            hybrid: Some(info),
            partition: None,
        });
    }
    if let Some(p) = extended.partition.as_ref() {
        let partitioned = partition::run(
            ctx,
            mol,
            vibrations,
            settings,
            &p.primary,
            &p.auxiliary,
            point,
        )?;
        return Ok(Sourced {
            field: partitioned.assembled.field.clone(),
            dipole: partitioned.assembled.dipole.clone(),
            dipole_asymmetry: partitioned.assembled.dipole_asymmetry,
            hybrid: None,
            partition: Some(partitioned),
        });
    }
    if extended.wants_dipoles() {
        let plan = Plan::full(
            vibrations.normal_modes.len(),
            settings.step,
            settings.four_mode_quartic,
        )?;
        let assembled = displacements::run(ctx, mol, vibrations, settings, &plan, point)?;
        return Ok(Sourced {
            field: assembled.field,
            dipole: assembled.dipole,
            dipole_asymmetry: assembled.dipole_asymmetry,
            hybrid: None,
            partition: None,
        });
    }
    // Nothing new asked: the force field exactly as it always ran.
    let field = force_field::run(ctx, mol, vibrations, settings, |c, m| {
        point(c, m).map(|p| (p.energy, p.gradient))
    })?;
    Ok(Sourced {
        field,
        dipole: None,
        dipole_asymmetry: 0.0,
        hybrid: None,
        partition: None,
    })
}

/// The resonance settings the newer methods run with: the GVPT2 window and
/// treatment of `engine.anharmonic.gvpt2` (its defaults when absent) and the
/// additions of `engine.anharmonic.resonances` (off when absent).
pub(crate) fn resonance_settings(resolved: &super::Controls) -> resonance::Settings {
    let additions = resolved.extended.resonances;
    resonance::Settings {
        fermi: resolved.gvpt2.unwrap_or_default(),
        fermi_coefficient: additions.and_then(|a| a.fermi_coefficient),
        darling_dennison: additions.and_then(|a| a.darling_dennison),
        second_order_couplings: additions.is_some_and(|a| a.second_order_couplings),
    }
}

/// What the post-processing methods returned, as result sub-blocks.
#[derive(Default)]
pub(crate) struct Post {
    pub(crate) intensities: Option<AnharmonicIntensityInfo>,
    pub(crate) resonances: Option<ResonanceTreatmentInfo>,
    pub(crate) threshold_free: Option<ThresholdFreeInfo>,
    pub(crate) selected_vci: Option<SelectedVciInfo>,
    pub(crate) ensemble: Option<EnsembleInfo>,
    pub(crate) partition: Option<PartitionInfo>,
    pub(crate) omitted: Vec<OmittedTerm>,
}

/// Run the post-processing methods the controls ask for on one force field
/// (and dipole surface): no electronic-structure work.
///
/// # Errors
/// Whatever the methods return.
#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per method, each filling its own sub-block"
)]
pub(crate) fn post(
    ctx: &Ctx,
    resolved: &super::Controls,
    constants: &QuarticForceField,
    sourced: &Sourced,
    hamiltonian: &watson::Hamiltonian,
) -> Result<Post> {
    let extended = &resolved.extended;
    let mut post = Post::default();
    let needs_levels = extended.resonances.is_some()
        || extended.intensities.is_some()
        || sourced.partition.is_some();
    let settings = resonance_settings(resolved);
    let levels = needs_levels
        .then(|| resonance::run(ctx, constants, &settings))
        .transpose()?;
    if let Some(levels) = levels.as_ref() {
        post.omitted.extend(&levels.omitted);
        if extended.resonances.is_some() {
            post.resonances = Some(resonance_info(levels, &settings));
        }
    }
    if let (Some(max_quanta), Some(levels)) = (extended.intensities, levels.as_ref()) {
        let dipole = sourced.dipole.as_ref().ok_or_else(|| QError::Internal {
            location: "anharmonic::extended::post".into(),
            message: "intensities were asked for and the force field carried no dipole".into(),
        })?;
        let spectrum = intensity::run(
            ctx,
            dipole,
            levels,
            &intensity::Settings {
                max_quanta,
                // Gas-phase dipoles always: an anharmonic job in an
                // environment is refused at the door
                // (`environment::refuse_other_properties`), so the
                // continuum-solvation caveat never applies here.
                continuum_solvent: false,
            },
        )?;
        post.omitted.extend(&spectrum.omitted);
        post.intensities = Some(AnharmonicIntensityInfo {
            treatment: treatment_name(spectrum.treatment).to_owned(),
            max_quanta,
            dipole_origin_bohr: [0.0; 3],
            dipole_asymmetry: sourced.dipole_asymmetry,
            omitted_three_distinct: spectrum.omitted_three_distinct,
            caveats: spectrum.caveats.clone(),
            bands: spectrum
                .bands
                .iter()
                .map(|band| AnharmonicBandInfo {
                    quanta: band.quanta.clone(),
                    energy: band.energy,
                    harmonic_energy: band.harmonic_energy,
                    transition_moment: band.transition_moment,
                    intensity: band.intensity,
                    harmonic_intensity: band.harmonic_intensity,
                    polyad: band.polyad.clone(),
                    weights: band.weights.clone(),
                })
                .collect(),
        });
    }
    if let Some(scheme) = extended.threshold_free {
        let found = hdcpt2::run(ctx, constants, &scheme)?;
        post.omitted.extend(&found.omitted);
        post.threshold_free = Some(threshold_free_info(&found, &scheme));
    }
    if let Some(settings) = extended.selected_vci.as_ref() {
        let found = selected_vci::run(ctx, hamiltonian, settings)?;
        post.omitted.extend(&found.omitted);
        let intensities = sourced
            .dipole
            .as_ref()
            .map(|d| found.intensities(d))
            .transpose()?;
        post.selected_vci = Some(selected_info(&found, settings, intensities.as_deref()));
    }
    if let Some(base) = extended.ensemble.as_ref() {
        let settings = ensemble::Settings {
            reference: if extended.resonances.is_some() {
                resonance_settings(resolved)
            } else {
                resonance::Settings::literature()
            },
            ..base.clone()
        };
        let found = ensemble::run(ctx, constants, sourced.dipole.as_ref(), &settings)?;
        post.omitted.extend(&found.omitted);
        post.ensemble = Some(ensemble_info(&found));
    }
    if let (Some(partitioned), Some(levels)) = (sourced.partition.as_ref(), levels.as_ref()) {
        let threshold = extended.partition.as_ref().and_then(|p| match p.auxiliary {
            partition::Auxiliary::Automatic(t) => Some(t),
            partition::Auxiliary::Given(_) => None,
        });
        post.partition = Some(PartitionInfo {
            primary: partitioned.partition.primary().to_vec(),
            auxiliary: partitioned.partition.auxiliary().to_vec(),
            spectators: partitioned.partition.spectators(),
            auxiliary_threshold: threshold,
            strengths: partitioned
                .strengths
                .iter()
                .map(|(mode, strength)| ModeStrengthInfo {
                    mode: *mode,
                    strength: *strength,
                })
                .collect(),
            evaluations: partitioned.assembled.field.evaluations,
            full_evaluations: partitioned.full_evaluations,
            undetermined_cubic: partitioned.assembled.undetermined_cubic,
            undetermined_quartic: partitioned.assembled.undetermined_quartic,
            fundamentals: partition::fundamentals(&partitioned.partition, levels),
        });
    }
    Ok(post)
}

fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

fn matrix(m: &qemicore_tensor::dense::Matrix<f64>, modes: usize) -> Vec<Vec<f64>> {
    (0..modes)
        .map(|i| (0..modes).map(|j| m.get(i, j)).collect())
        .collect()
}

fn level_info(level: &resonance::Level) -> Gvpt2Level {
    Gvpt2Level {
        quanta: level.quanta.clone(),
        energy: level.energy,
        deperturbed: level.deperturbed,
        polyad: level.polyad.clone(),
        weights: level.weights.clone(),
    }
}

fn resonance_info(found: &Resonances, settings: &resonance::Settings) -> ResonanceTreatmentInfo {
    let modes = found.harmonic.len();
    ResonanceTreatmentInfo {
        treatment: treatment_name(found.treatment).to_owned(),
        fermi_coefficient: settings.fermi_coefficient,
        darling_dennison_detection: settings.darling_dennison.is_some(),
        second_order_couplings: found.second_order_couplings,
        fermi: found
            .fermi
            .iter()
            .map(|f| {
                let c: &gvpt2::Candidate = &f.candidate;
                FermiCandidateInfo {
                    candidate: Gvpt2Candidate {
                        kind: kind_name(c.kind).to_owned(),
                        modes: c.modes,
                        detuning: c.detuning,
                        force_constant: c.force_constant,
                        coupling: c.coupling,
                        two_level_error: c.two_level_error,
                        treated: c.treated,
                    },
                    coefficient: finite(f.coefficient),
                    by_two_level: f.by_two_level,
                    by_coefficient: f.by_coefficient,
                }
            })
            .collect(),
        darling_dennison: found
            .darling_dennison
            .iter()
            .map(|d| DarlingDennisonInfo {
                kind: match d.kind {
                    DdKind::OneOne => "1-1",
                    DdKind::TwoTwo => "2-2",
                }
                .to_owned(),
                modes: d.modes,
                detuning: d.detuning,
                coupling: d.coupling,
                coefficient: finite(d.coefficient),
                weighted: finite(d.weighted),
                treated: d.treated,
            })
            .collect(),
        anharmonic_constants: matrix(&found.anharmonic_constants, modes),
        fundamentals: found.fundamentals.iter().map(level_info).collect(),
        zero_point_energy: found.zero_point_energy,
    }
}

fn variant_name(variant: hdcpt2::Variant) -> &'static str {
    match variant {
        hdcpt2::Variant::Hdcpt2 => "hdcpt2",
        hdcpt2::Variant::Dcpt2 => "dcpt2",
    }
}

fn threshold_free_info(found: &hdcpt2::Hdcpt2, scheme: &hdcpt2::Settings) -> ThresholdFreeInfo {
    let hybrid = scheme.variant == hdcpt2::Variant::Hdcpt2;
    ThresholdFreeInfo {
        variant: variant_name(found.variant).to_owned(),
        alpha: hybrid.then_some(scheme.alpha),
        beta: hybrid.then_some(scheme.beta),
        anharmonic_constants: matrix(&found.anharmonic_constants, found.harmonic.len()),
        fundamentals: found.fundamentals.clone(),
        zero_point_energy: found.zero_point_energy,
        replaced: found
            .replaced
            .iter()
            .map(|r| ReplacedTermInfo {
                constant: r.constant,
                denominator_modes: r.denominator_modes,
                denominator: r.denominator,
                vpt2: finite(r.vpt2),
                dcpt2: r.dcpt2,
                lambda: r.lambda,
                used: r.used,
            })
            .collect(),
    }
}

fn selected_info(
    found: &selected_vci::SelectedVci,
    settings: &selected_vci::Settings,
    intensities: Option<&[f64]>,
) -> SelectedVciInfo {
    SelectedVciInfo {
        selection_threshold: settings.selection_threshold,
        pt2_threshold: settings.pt2_threshold,
        configurations: found.configurations,
        blocks: found.blocks,
        parities: found.parities,
        iterations: found.iterations.len(),
        converged: found.converged,
        screened_terms: found.screened_terms,
        largest_screened: found.largest_screened,
        states: found
            .states
            .iter()
            .enumerate()
            .map(|(index, state)| SelectedVciStateInfo {
                energy: state.energy,
                excitation: state.excitation,
                pt2: state.pt2,
                corrected_excitation: state.corrected_excitation,
                contributions: state
                    .contributions
                    .iter()
                    .map(|c| VciContribution {
                        occupation: c.occupation.clone(),
                        weight: c.weight,
                    })
                    .collect(),
                block: state.block,
                intensity: intensities.and_then(|i| i.get(index).copied()),
            })
            .collect(),
    }
}

fn ensemble_info(found: &ensemble::Ensemble) -> EnsembleInfo {
    EnsembleInfo {
        members: found.members.len(),
        failed_members: found
            .members
            .iter()
            .filter(|m| !m.succeeded)
            .map(|m| m.label.clone())
            .collect(),
        bands: found
            .bands
            .iter()
            .map(|b| EnsembleBandInfo {
                quanta: b.quanta.clone(),
                value: b.value,
                intensity: b.intensity,
                reference: b.reference,
                range: b.range,
                spread: b.spread,
                intensity_range: b.intensity_range,
                mixing: b.mixing,
                treatment: match b.treatment {
                    ensemble::BandTreatment::Perturbative => "perturbative",
                    ensemble::BandTreatment::Escalated => "escalated",
                }
                .to_owned(),
                reasons: b
                    .reasons
                    .iter()
                    .map(|r| {
                        match r {
                            ensemble::Reason::FrequencySpread => "frequency-spread",
                            ensemble::Reason::IntensitySpread => "intensity-spread",
                            ensemble::Reason::Mixing => "mixing",
                        }
                        .to_owned()
                    })
                    .collect(),
                residual_error: b.residual_error,
                local_modes: b.local_modes.clone(),
                local_vci: b.local_vci,
                local_weight: b.local_weight,
            })
            .collect(),
    }
}

/// What the capabilities document says of the newer controls.
pub(crate) fn capabilities() -> serde_json::Value {
    let vci = selected_vci::Settings::default();
    let ensemble = ensemble::Settings::default();
    let escalation = ensemble::Escalation::default();
    serde_json::json!({
        "intensities": {
            "max_quanta": {"default": intensity::DEFAULT_MAX_QUANTA, "max": intensity::MAX_QUANTA},
            "dipoles": "the SCF dipole of the same SCF as each displaced gradient, nuclear term included, about the coordinate origin",
            "result": "anharmonic.intensities"
        },
        "resonances": {
            "presets": PRESETS,
            "literature": {"fermi_coefficient": resonance::DEFAULT_COEFFICIENT_THRESHOLD, "darling_dennison": "1-1 and 2-2 at the library defaults"},
            "darling_dennison_defaults_cm1": {
                "max_detuning_11": resonance::DEFAULT_DD11_MAX_DETUNING, "min_coupling_11": resonance::DEFAULT_DD11_MIN_COUPLING,
                "max_detuning_22": resonance::DEFAULT_DD22_MAX_DETUNING, "min_coupling_22": resonance::DEFAULT_DD22_MIN_COUPLING
            },
            "fermi_window": "engine.anharmonic.gvpt2's (its defaults when absent)",
            "result": "anharmonic.resonances"
        },
        "threshold_free": {"variants": ["hdcpt2", "dcpt2"], "alpha_cm2": hdcpt2::DEFAULT_ALPHA, "beta_cm-2": hdcpt2::DEFAULT_BETA, "switch": "Piccardo, Bloino and Barone 2015 eq 73", "result": "anharmonic.threshold_free"},
        "selected_vci": {
            "states": vci.states, "selection_threshold_cm1": vci.selection_threshold,
            "pt2_threshold_cm1": vci.pt2_threshold, "max_configurations": vci.max_configurations,
            "error": "each state's Epstein-Nesbet second-order correction, reported on the state (not in the energy budget)",
            "replaces": "the dense VCI: with selected_vci the dense VCI neither runs nor is admitted against its configuration ceiling (anharmonic.vci absent), and engine.anharmonic.vci is refused beside it; the selected space's sparse workspace is not in the plan's memory figure",
            "result": "anharmonic.selected_vci"
        },
        "ensemble": {
            "martin_grid_cm1": ensemble.martin_grid, "dd_grid_cm1": ensemble.dd_grid,
            "coefficient_grid": ensemble.coefficient_grid, "max_quanta": ensemble.max_quanta,
            "frequency_tolerance_cm1": ensemble.frequency_tolerance, "intensity_tolerance": ensemble.intensity_tolerance,
            "min_weight": ensemble.min_weight,
            "escalation": {"couplers": escalation.couplers, "min_coupling": escalation.min_coupling, "max_modes": escalation.max_modes, "levels": escalation.levels},
            "reference": "the GVPT2 of engine.anharmonic.resonances, else the literature protocol",
            "result": "anharmonic.ensemble: per band value, spread (model-form sensitivity), mixing, treatment, reasons, residual error"
        },
        "hybrid": {
            "level": "method, functional, basis of the lower level (each defaults to the job's; at least one must differ)",
            "geometry": "hybrid.geom, the lower level's stationary geometry; absent, the job's, which must be stationary there too",
            "gate": {"warn_overlap": hybrid::DEFAULT_WARN_OVERLAP, "min_overlap": hybrid::DEFAULT_MIN_OVERLAP},
            "cost": "a lower-level Hessian (6N gradients) and force field (2M^2 + 2M + 1) beside the job's Hessian",
            "result": "anharmonic.hybrid; a pair below warn_overlap raises ANHARMONIC_HYBRID_OVERLAP, one below min_overlap refuses"
        },
        "partition": {
            "primary": "zero-based modes, ascending wavenumber",
            "auxiliary": "listed, or automatic by auxiliary_threshold",
            "auxiliary_threshold": partition::DEFAULT_AUXILIARY_THRESHOLD,
            "cost": "1 + 4(N_P + N_A) + 4 * pairs with a primary",
            "result": "anharmonic.partition; spectators harmonic"
        },
        "combinations_refused": ["partition with four_mode_quartic", "partition with hybrid", "hybrid with four_mode_quartic"]
    })
}
