//! Explicit spin selection and bounded serialization for native model jobs.

use super::{
    Output, SelectedReport,
    projector::{Projector, RadialReport},
};
use crate::model::spin::{Family, State};
use qemicore_common::Result;
use qemicore_mol::Molecule;
use qemicore_scf::rohf::Convention;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Reference {
    #[default]
    Rhf,
    Uhf,
    RohfRoothaan,
    RohfDavidson,
}

impl Reference {
    pub(super) fn family(self) -> Option<Family> {
        match self {
            Self::Rhf => None,
            Self::Uhf => Some(Family::Uhf),
            Self::RohfRoothaan => Some(Family::Rohf(Convention::Roothaan)),
            Self::RohfDavidson => Some(Family::Rohf(Convention::Davidson)),
        }
    }

    pub(super) fn algorithm(self, projector: Projector) -> Result<&'static str> {
        if matches!(projector, Projector::AnalyticAngularExtended) {
            return Ok(match self {
                Self::Rhf => projector.algorithm(),
                Self::Uhf => "native-model-surface/analytic-angular-extended/uhf/1",
                Self::RohfRoothaan => {
                    "native-model-surface/analytic-angular-extended/rohf-roothaan/1"
                }
                Self::RohfDavidson => {
                    "native-model-surface/analytic-angular-extended/rohf-davidson/1"
                }
            });
        }
        if matches!(self, Self::Rhf) {
            return Ok(projector.algorithm());
        }
        if !matches!(projector, Projector::AnalyticAngularWide) {
            return Err(super::invalid(
                "open-shell model references require projector=analytic_angular_wide or analytic_angular_extended",
            ));
        }
        Ok(match self {
            Self::Rhf => projector.algorithm(),
            Self::Uhf => "native-model-surface/analytic-angular-wide/uhf/1",
            Self::RohfRoothaan => "native-model-surface/analytic-angular-wide/rohf-roothaan/1",
            Self::RohfDavidson => "native-model-surface/analytic-angular-wide/rohf-davidson/1",
        })
    }

    pub(super) fn scf_identity(self) -> Value {
        if matches!(self, Self::Rhf) {
            return super::scf_identity();
        }
        let defaults = qemicore_scf::model::Settings::default();
        json!({ "convergence": 1e-11, "max_iterations": 256,
            "linear_dependency_threshold": defaults.linear_dependency_threshold,
            "diis_space": defaults.diis_space, "guess": "core", "fock": "dense",
            "electric_field": [0.0, 0.0, 0.0], "stability": "none",
            "reference": self, "diis": if matches!(self, Self::Uhf) { "coupled-spin" } else { "effective-fock" } })
    }
}

pub(super) fn output(state: State<'_>, molecule: Molecule, optimization: Option<Value>) -> Output {
    let energy_hartree = state.energy_total();
    let forces_hartree_per_bohr = state.forces();
    let (model, budget) = match &state {
        State::Uhf(g) => (g.reference.model(), g.reference.budget()),
        State::Rohf(g) => (g.reference.model(), g.reference.budget()),
    };
    let effective_charges = model.hamiltonian.effective_charges.clone();
    let removed_core_electrons = model.hamiltonian.removed_core_electrons;
    let occupation = model.hamiltonian.occupation;
    let valence_occupation = [occupation.alpha, occupation.beta];
    let scf_budget = budget.clone();
    // Read-only native reference types deliberately cannot transfer their
    // private model payload. Copy only bounded value reports, not AO matrices.
    // The enclosing document reservation covers these owned serialization data.
    let value_refinement = model
        .refinement
        .iter()
        .map(|r| {
            SelectedReport::Analytic(RadialReport {
                atom: r.atom,
                radial_order: r.radial_order,
                comparison_order: r.comparison_order,
                changes: r.value.clone(),
            })
        })
        .collect();
    let (gradient_hartree_per_bohr, refinement, energy_consistency_change_hartree) = match state {
        State::Uhf(g) => (g.gradient, g.refinement, g.energy_consistency_change),
        State::Rohf(g) => (g.gradient, g.refinement, g.energy_consistency_change),
    };
    let derivative_refinement = refinement
        .into_iter()
        .map(|axes| {
            axes.map(|reports| {
                reports
                    .into_iter()
                    .map(|r| {
                        SelectedReport::Analytic(RadialReport {
                            atom: r.atom,
                            radial_order: r.radial_order,
                            comparison_order: r.comparison_order,
                            changes: r.changes,
                        })
                    })
                    .collect()
            })
        })
        .collect();
    Output {
        envelope: None,
        molecule,
        energy_hartree,
        gradient_hartree_per_bohr,
        forces_hartree_per_bohr,
        effective_charges,
        removed_core_electrons,
        valence_occupation,
        scf_budget,
        value_refinement,
        derivative_refinement,
        energy_consistency_change_hartree,
        optimization,
    }
}
