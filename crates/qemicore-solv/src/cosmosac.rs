//! COSMO-SAC activity coefficients on qemicore's own conductor surfaces,
//! clean-room from the published equations.
//!
//! # What it is
//!
//! COSMO-SAC (Lin and Sandler 2002; Hsieh, Sandler and Lin 2010) is a
//! COSMO-based activity-coefficient model. It reads one quantum-chemical
//! object per molecule, the screening charges a perfect conductor carries on
//! the molecule's cavity ([`crate::conductor`]), and turns their area
//! distribution, the σ-profile, into activity coefficients by the
//! statistical thermodynamics of pairwise-interacting surface segments.
//! This module implements both models from the equations and Tables 1–2 of
//! the open benchmark paper of Bell *et al.* (2020), which tabulates every
//! equation and constant; no code was read or copied.
//!
//! | Module | What it does |
//! |---|---|
//! | [`parameters`] | The published 2002 and 2010 constants and the exchange energy `ΔW` |
//! | [`profile`] | σ-averaging (eqs 3–4), bonding classes and the 2010 three-way split (eqs 9–13) |
//! | [`activity`] | Segment equations, residual and Staverman–Guggenheim terms, `γ` and `γ∞` |
//! | [`partition`] | Partition coefficients (`log P_ow`), transfer free energies, the vapour-pressure route to `ΔG_solv` |
//!
//! [`run`] is the entry point the workflow layer calls for a mixture's
//! activity coefficients with their level-transfer uncertainty;
//! [`octanol_water`] does the same for `log P_ow`.
//!
//! # What it can and cannot predict
//!
//! - **Can:** activity coefficients in any liquid mixture of neutral
//!   molecules made of the elements the cavity covers, infinite-dilution
//!   activity coefficients, and from them liquid–liquid partition
//!   coefficients and transfer free energies, given the phases' molar
//!   volumes (which COSMO-SAC does not predict).
//! - **Cannot:** a gas-to-solution solvation free energy on its own. That
//!   needs the pure solute's vapour pressure; [`partition::solvation_free_energy`]
//!   takes it as experimental input and says so in its name and signature.
//!   Ions (no parameters; refused), conformer ensembles (one surface per
//!   component), the dispersion term of COSMO-SAC-dsp, and liquid densities
//!   are all outside it.
//!
//! # The level mismatch, stated
//!
//! The published constants were fitted to σ-profiles from DMol3 VWN-BP/DNP
//! conductor surfaces on DMol3's cavity. qemicore's surfaces differ in
//! level (Hartree–Fock or another functional, Gaussian basis sets), in
//! cavity (scaled Bondi radii, a smooth switching surface) and in
//! discretisation, so σ itself differs: Hartree–Fock overpolarises and
//! widens the profile. The constants are therefore a transfer, not a fit,
//! and every result carries a level-transfer uncertainty: the spread of the
//! result when every averaged σ is scaled by `1 ± δ`
//! ([`UncertaintyModel::sigma_scale_relative`], default
//! [`LEVEL_TRANSFER_SIGMA`]). The same knob, [`Parameters::sigma_scale`], is
//! the calibration a caller can apply; it defaults to 1, the published
//! model.
//!
//! Measured on ethanol at the geometry of the published DMol3 surface, the
//! root of the second σ-moment ratio qemicore/DMol3 is 1.033 for RHF/6-31G
//! on qemicore's default cavity (1.2 × Bondi), 1.18 for RHF/6-31G on
//! DMol3's radii, 1.05 for RHF/6-31G* on DMol3's radii, and 0.63 for
//! RHF/STO-3G (which underpolarises): the choice of level and cavity moves
//! σ by 3–18 % among sensible small-basis choices, and `δ = 0.1` is the
//! middle of that band.
//!
//! # Accuracy on qemicore surfaces
//!
//! On the vendored `log P_ow` set (17 H/C/O neutrals from PubChem 3D
//! conformers, HSDB values; `data/solvation/cosmosac/`), RHF/6-31G default
//! cavity surfaces with the published 2010 constants give an RMSE of 0.38
//! log units on the nine training molecules and 0.53 on the eight held-out
//! ones ([`LOGP_BENCHMARK_RMSE`]); errors are largest for the most
//! hydrophobic solutes (benzene, toluene, 1-octanol, phenol are all
//! predicted too hydrophilic, the missing-dispersion signature that
//! COSMO-SAC-dsp addresses). [`Parameters::refit_rhf_631g`] is the opt-in
//! two-constant refit (σ-scale 0.93, residual `a_eff` 6.75 Å²): 0.35 and
//! 0.46. A σ-scale-only refit lowers the training RMSE (0.36) but raises the
//! held-out one (0.58), and was rejected.

pub mod activity;
pub mod parameters;
pub mod partition;
pub mod profile;

pub use activity::{Activity, activity as activity_coefficients};
pub use parameters::{Averaging, Class, Parameters, Variant};
pub use partition::{Partition, Phase};
pub use profile::{Component, ProfileSettings, component};

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

/// The default relative level-transfer uncertainty on σ: the middle of the
/// 3–18 % spread of `√(M₂,qemicore / M₂,DMol3)` measured on ethanol for
/// small-basis RHF levels and two cavities (module documentation).
pub const LEVEL_TRANSFER_SIGMA: f64 = 0.1;

/// Held-out `log P_ow` RMSE, log units, of the published COSMO-SAC 2010
/// constants on qemicore RHF/6-31G default-cavity surfaces (eight H/C/O
/// neutrals; module documentation). Heuristic: a small set, one level.
pub const LOGP_BENCHMARK_RMSE: f64 = 0.53;

/// The same for [`Parameters::refit_rhf_631g`].
pub const LOGP_BENCHMARK_RMSE_REFIT: f64 = 0.46;

/// How the level-transfer uncertainty is estimated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UncertaintyModel {
    /// The relative uncertainty `δ` of every averaged σ; `0` switches the
    /// estimate off. Default [`LEVEL_TRANSFER_SIGMA`].
    pub sigma_scale_relative: f64,
}

impl Default for UncertaintyModel {
    fn default() -> Self {
        Self {
            sigma_scale_relative: LEVEL_TRANSFER_SIGMA,
        }
    }
}

/// A COSMO-SAC mixture calculation.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    /// The model's constants.
    pub parameters: Parameters,
    /// The components, built by [`component`] (or tabulated).
    pub components: &'a [Component],
    /// Their mole fractions; a zero gives that component's `γ∞`.
    pub x: &'a [f64],
    /// Temperature, K.
    pub temperature: f64,
    /// The level-transfer uncertainty.
    pub uncertainty: UncertaintyModel,
}

/// The activity coefficients with their uncertainty and caveats.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The activity coefficients at the requested σ-scale.
    pub activity: Activity,
    /// Half the spread of `ln γ_i` between σ-scales `1 − δ` and `1 + δ`;
    /// `None` when switched off or when a component is tabulated (it has no
    /// segments to rescale).
    pub ln_gamma_sigma: Option<Vec<f64>>,
    /// Plain-language caveats: the level mismatch always, and any area that
    /// fell outside the σ-grid.
    pub warnings: Vec<String>,
}

/// The activity coefficients of a mixture with their level-transfer
/// uncertainty (module documentation).
///
/// # Errors
/// As [`activity::activity`], and [`QError::InvalidInput`] for a negative
/// or non-finite `δ` or one of 1 or more.
pub fn run(ctx: &Ctx, request: &Request<'_>) -> Result<Report> {
    let ctx = ctx.child("cosmosac");
    ctx.check_cancelled()?;
    let p = &request.parameters;
    let activity = activity::activity(p, request.components, request.x, request.temperature)?;
    let ln_gamma_sigma = spread(
        p,
        request.components,
        request.uncertainty.sigma_scale_relative,
        |components| {
            Ok(activity::activity(p, components, request.x, request.temperature)?.ln_gamma)
        },
    )?;
    Ok(Report {
        activity,
        ln_gamma_sigma,
        warnings: warnings(request.components),
    })
}

/// A 1-octanol/water partition with its level-transfer uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct OctanolWater {
    /// The partition at the requested σ-scale.
    pub partition: Partition,
    /// Half the spread of `log P_ow` between σ-scales `1 ∓ δ`.
    pub log10_k_sigma: Option<f64>,
    /// The held-out benchmark RMSE of these parameters on qemicore
    /// RHF/6-31G surfaces, log units, when the parameters are one of the two
    /// benchmarked sets ([`LOGP_BENCHMARK_RMSE`],
    /// [`LOGP_BENCHMARK_RMSE_REFIT`]); it applies to surfaces of that level
    /// and cavity only, and `None` for any other set.
    pub benchmark_rmse: Option<f64>,
    /// Caveats, as [`Report::warnings`].
    pub warnings: Vec<String>,
}

/// `log P_ow` of `solute` ([`partition::octanol_water`]) with its
/// level-transfer uncertainty.
///
/// # Errors
/// As [`partition::octanol_water`] and [`run`].
pub fn octanol_water(
    ctx: &Ctx,
    parameters: &Parameters,
    solute: &Component,
    octanol: &Component,
    water: &Component,
    temperature: f64,
    uncertainty: UncertaintyModel,
) -> Result<OctanolWater> {
    let ctx = ctx.child("cosmosac");
    ctx.check_cancelled()?;
    let partition = partition::octanol_water(parameters, solute, octanol, water, temperature)?;
    let components = [solute.clone(), octanol.clone(), water.clone()];
    let log10_k_sigma = spread(
        parameters,
        &components,
        uncertainty.sigma_scale_relative,
        |c| {
            Ok(vec![
                partition::octanol_water(parameters, &c[0], &c[1], &c[2], temperature)?.log10_k,
            ])
        },
    )?
    .map(|s| s[0]);
    let benchmark_rmse = if *parameters == Parameters::published(Variant::Sac2010) {
        Some(LOGP_BENCHMARK_RMSE)
    } else if *parameters == Parameters::refit_rhf_631g() {
        Some(LOGP_BENCHMARK_RMSE_REFIT)
    } else {
        None
    };
    Ok(OctanolWater {
        partition,
        log10_k_sigma,
        benchmark_rmse,
        warnings: warnings(&components),
    })
}

/// Half the spread of `f` between every component rescaled to
/// `σ-scale × (1 ∓ δ)`; `None` for `δ = 0` or a tabulated component.
fn spread<F>(
    parameters: &Parameters,
    components: &[Component],
    delta: f64,
    f: F,
) -> Result<Option<Vec<f64>>>
where
    F: Fn(&[Component]) -> Result<Vec<f64>>,
{
    if !(delta.is_finite() && (0.0..1.0).contains(&delta)) {
        return Err(QError::InvalidInput {
            field: "cosmosac.uncertainty.sigma_scale_relative".into(),
            message: format!("must be in [0, 1), got {delta}"),
        });
    }
    if delta == 0.0 || components.iter().any(|c| c.segments.is_empty()) {
        return Ok(None);
    }
    let at = |factor: f64| -> Result<Vec<f64>> {
        let scaled = components
            .iter()
            .map(|c| c.rescaled(parameters, parameters.sigma_scale * factor))
            .collect::<Result<Vec<_>>>()?;
        f(&scaled)
    };
    let up = at(1.0 + delta)?;
    let down = at(1.0 - delta)?;
    Ok(Some(
        up.iter()
            .zip(&down)
            .map(|(a, b)| 0.5 * (a - b).abs())
            .collect(),
    ))
}

fn warnings(components: &[Component]) -> Vec<String> {
    let mut out = vec![
        "COSMO-SAC constants were fitted to DMol3 VWN-BP/DNP surfaces; on qemicore surfaces \
         they are transferred, not refitted (level-transfer uncertainty attached)"
            .to_owned(),
    ];
    for c in components {
        if c.out_of_grid > 0.0 {
            out.push(format!(
                "{}: {:.3} Å² of {:.3} Å² has |σ| > 0.025 e/Å² and is left out of the profile",
                c.name, c.out_of_grid, c.area
            ));
        }
        if c.rejected > 0.0 {
            out.push(format!(
                "{}: {:.3} Å² rejected below the minimum segment area",
                c.name, c.rejected
            ));
        }
    }
    out
}
