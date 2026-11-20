//! Complete motion-group correspondence for independent intrinsic rotor models.
//!
//! The angular action is generally not faithful: identical torus actions from
//! different nuclear permutations still contribute to configurational counting.
//! Numerical model admission does not establish physical thermochemical accuracy
//! or quantum nuclear-spin sectors.

use super::{Fourier, MAX_CUTOFF, MAX_HARMONICS, counting, finite, variable};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::{Molecule, topology::Topology};
use qemicore_tensor::workspace::Reservation;

mod angular;
mod polynomial;
#[cfg(test)]
mod tests;

/// Explicit complete-group, angular and supplied-model admission controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Complete geometric configuration-group controls.
    pub counting: counting::Settings,
    /// Minimum sine between a chart arm and its hinge axis, in (0, 1].
    pub minimum_chart_sine: f64,
    /// Positive circular phase-composition tolerance, less than pi, in radians.
    pub angular_tolerance_radians: f64,
    /// Positive whole summed-potential envelope tolerance, Hartree.
    pub potential_tolerance_hartree: f64,
    /// Positive per-coordinate inertia envelope / destination mean, less than one.
    pub relative_inertia_tolerance: f64,
    /// Positive generator-times-member action-composition ceiling.
    pub max_action_products: u64,
    /// Positive operation-times-coordinate model-comparison ceiling.
    pub max_model_comparisons: u64,
}

/// A full-circle independent potential and intrinsic inertia at the reference.
#[derive(Debug, Clone, Copy)]
pub struct Model<'a> {
    /// Bridge axis; reversing both endpoints keeps the relative-angle convention.
    pub axis: [usize; 2],
    /// Supplied potential with its explicit constant energy origin.
    pub potential: Fourier<'a>,
    /// Supplied positive intrinsic inertia, not a fitted constant substitute.
    pub inertia: variable::Inertia<'a>,
}

/// Canonical copy of the model actually checked.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelEvidence {
    /// Canonical undirected axis.
    pub axis: [usize; 2],
    /// Supplied potential constant, Hartree; constants cancel only in the full sum.
    pub potential_offset_hartree: f64,
    /// Cosine/sine potential coefficients, starting at harmonic one, Hartree.
    pub potential_coefficients_hartree: Vec<[f64; 2]>,
    /// Inertia Fourier constant, electron-mass Bohr squared.
    pub inertia_mean_au: f64,
    /// Cosine/sine inertia coefficients in the same units.
    pub inertia_coefficients_au: Vec<[f64; 2]>,
}

/// Pullback induced by one nuclear permutation, in canonical axis order.
#[derive(Debug, Clone, PartialEq)]
pub struct Action {
    /// Output coordinate `i` reads input coordinate `axis_map[i]`.
    pub axis_map: Vec<usize>,
    /// Added reference phases, in [-pi, pi), radians.
    pub phases_radians: Vec<f64>,
}

/// Analytic Fourier envelope checks for one complete nuclear permutation.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelCheck {
    /// Per-coordinate potential difference envelopes, Hartree.
    pub potential_errors_hartree: Vec<f64>,
    /// Sum of all coordinate potential envelopes, Hartree.
    pub total_potential_error_hartree: f64,
    /// Inertia difference envelopes divided by destination inertia means.
    pub relative_inertia_errors: Vec<f64>,
    /// Both the whole-potential and every inertia gate passed.
    pub accepted: bool,
}

/// Complete numerical correspondence or complete evidence of model mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Every admitted permutation respects the supplied model at the given gates.
    ObservedEquivariance,
    /// At least one permutation violates a model gate; no subgroup is adopted.
    ModelMismatch,
}

/// Full freshly reconstructed counting, action and supplied-model evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    /// Explicit controls actually used.
    pub settings: Settings,
    /// Rebuilt full geometric group; no supplied counting record is trusted.
    pub counting: counting::Counting,
    /// Canonical checked models, in counting-axis order.
    pub models: Vec<ModelEvidence>,
    /// [left arm, first pivot, second pivot, right arm], in counting-axis order.
    pub charts: Vec<[usize; 4]>,
    /// One action per counting permutation, including repeated angular actions.
    pub actions: Vec<Action>,
    /// Largest circular phase residual from all audited action products, radians.
    pub maximum_composition_error_radians: f64,
    /// Number of audited action products.
    pub action_products: u64,
    /// One complete model check per counting permutation.
    pub checks: Vec<ModelCheck>,
    /// Number of operation/coordinate comparisons.
    pub model_comparisons: u64,
    /// Explicit model admission, separate from geometric counting.
    pub status: Status,
}

impl Analysis {
    /// Require every complete-group model check, never selecting a subgroup.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` on supplied-model mismatch.
    pub fn into_accepted(self) -> Result<Self> {
        if self.status == Status::ObservedEquivariance {
            Ok(self)
        } else {
            Err(unreachable(
                "equivariance under the complete motion group",
                format!(
                    "{} of {} nuclear permutations fail; no subgroup adopted",
                    self.checks.iter().filter(|c| !c.accepted).count(),
                    self.checks.len()
                ),
            ))
        }
    }
}

/// Whole peak including rebuilt counting evidence and retained model/action checks.
/// Input models and returned storage after the call are caller-owned.
///
/// # Errors
/// Refuses invalid domain sizes, complete-group controls or model/action gates.
pub fn workspace_bytes(atoms: usize, axes: usize, s: Settings) -> Result<u64> {
    validate_settings(s)?;
    Ok(counting::workspace_bytes(atoms, axes, s.counting)? + action_bytes(axes, s))
}

fn action_bytes(axes: usize, s: Settings) -> u64 {
    (4 << 20) + u64::from(s.counting.max_group_order) * (32 * axes as u64 + 160)
}

/// Rebuild counting, all angular actions, exact coefficient-shift comparisons.
/// The complete sum potential and each transformed intrinsic inertia are checked.
/// A model mismatch retains all evidence without permission to adopt a divisor.
///
/// # Errors
/// Refuses malformed models/geometry/controls, unresolved charts, nonclosing
/// actions, exhausted work/memory and cancellation, without a partial analysis.
pub fn run(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    masses_u: &[f64],
    models: &[Model<'_>],
    settings: Settings,
) -> Result<Analysis> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes(molecule.len(), models.len(), settings)?;
    let workspace = ctx.reserve_memory(bytes)?;
    let _actions_owner = Reservation::new(&workspace, action_bytes(models.len(), settings))?;
    for model in models {
        polynomial::validate(*model)?;
    }
    let axes: Vec<_> = models.iter().map(|m| m.axis).collect();
    let counting = counting::run(
        &workspace.child("configuration-counting"),
        molecule,
        topology,
        &axes,
        masses_u,
        settings.counting,
    )?;
    let _counting_owner = Reservation::new(
        &workspace,
        counting::workspace_bytes(molecule.len(), models.len(), settings.counting)?,
    )?;
    let models = canonical_models(models, &counting.axes)?;
    let (charts, actions) = angular::run(
        &workspace.child("angular-actions"),
        molecule,
        topology,
        &counting,
        settings,
    )?;
    let (maximum_composition_error_radians, action_products) = angular::closure(
        &workspace.child("action-closure"),
        &counting,
        &actions,
        settings,
    )?;
    let (checks, model_comparisons) = polynomial::run(
        &workspace.child("model-equivariance"),
        &models,
        &actions,
        settings,
    )?;
    let status = if checks.iter().all(|c| c.accepted) {
        Status::ObservedEquivariance
    } else {
        Status::ModelMismatch
    };
    workspace.check_cancelled()?;
    Ok(Analysis {
        settings,
        counting,
        models,
        charts,
        actions,
        maximum_composition_error_radians,
        action_products,
        checks,
        model_comparisons,
        status,
    })
}

fn canonical_models(models: &[Model<'_>], axes: &[[usize; 2]]) -> Result<Vec<ModelEvidence>> {
    axes.iter()
        .map(|&axis| {
            let m = models
                .iter()
                .find(|m| {
                    let mut candidate = m.axis;
                    candidate.sort_unstable();
                    candidate == axis
                })
                .ok_or_else(|| invalid("missing model for a counted axis"))?;
            Ok(ModelEvidence {
                axis,
                potential_offset_hartree: m.potential.offset.as_hartree(),
                potential_coefficients_hartree: m
                    .potential
                    .coefficients
                    .iter()
                    .map(|c| c.map(qemicore_common::units::Energy::as_hartree))
                    .collect(),
                inertia_mean_au: m.inertia.mean,
                inertia_coefficients_au: m.inertia.coefficients.to_vec(),
            })
        })
        .collect()
}

fn validate_settings(s: Settings) -> Result<()> {
    if !s.minimum_chart_sine.is_finite()
        || s.minimum_chart_sine <= 0.
        || s.minimum_chart_sine > 1.
        || !s.angular_tolerance_radians.is_finite()
        || s.angular_tolerance_radians <= 0.
        || s.angular_tolerance_radians >= std::f64::consts::PI
        || !s.potential_tolerance_hartree.is_finite()
        || s.potential_tolerance_hartree <= 0.
        || !s.relative_inertia_tolerance.is_finite()
        || s.relative_inertia_tolerance <= 0.
        || s.relative_inertia_tolerance >= 1.
        || s.max_action_products == 0
        || s.max_model_comparisons == 0
    {
        return Err(invalid(
            "expected finite positive angular/model gates and work ceilings",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "rotor model equivariance".into(),
        message: message.into(),
    }
}
fn unreachable(target: &str, achieved: String) -> QError {
    QError::TargetUnreachable {
        target: target.into(),
        achieved,
    }
}
