//! Internal typed dispatch and radial-only serialization for model documents.

use super::{Output, SelectedReport};
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_ints::relativistic::semilocal::{Site, analytic};
use qemicore_mol::Molecule;
use qemicore_opt::{Constraint, Optimized, Settings};
use qemicore_scf::grad::autodiff::{self, analytic_model};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeSeq};
use serde_json::Value;

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Projector {
    #[default]
    ReferenceQuadrature,
    AnalyticAngular,
    AnalyticAngularWide,
    AnalyticAngularExtended,
}

impl Projector {
    pub(super) fn algorithm(self) -> &'static str {
        match self {
            Self::ReferenceQuadrature => "native-model-surface/4",
            Self::AnalyticAngular => "native-model-surface/analytic-angular/1",
            Self::AnalyticAngularWide => "native-model-surface/analytic-angular-wide/1",
            Self::AnalyticAngularExtended => "native-model-surface/analytic-angular-extended/1",
        }
    }
}

pub(super) enum Surface {
    Reference(crate::model::Surface),
    Analytic(crate::model::analytic::Surface),
    Wide(crate::model::analytic::wide::Surface),
    Spin(crate::model::spin::Surface),
    Extended(crate::model::extended::Surface),
}

pub(super) enum State<'ctx> {
    Reference(autodiff::ModelGradient),
    Analytic(analytic_model::ModelGradient),
    Spin(crate::model::spin::State<'ctx>),
    Extended(qemicore_scf::model::extended::Evaluation<crate::model::extended::State<'ctx>>),
}

pub(super) struct Optimization<'ctx> {
    pub(super) optimization: Optimized,
    pub(super) final_state: State<'ctx>,
}

impl Surface {
    pub(super) fn new(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        sites: &[Site<'_>],
        request: &super::Request,
    ) -> Result<Self> {
        let settings = request.quadrature;
        let projector = request.projector;
        let reference = request.reference;
        reference.algorithm(projector)?;
        if matches!(projector, Projector::AnalyticAngularExtended) {
            return crate::model::extended::Surface::new(
                ctx,
                mol,
                basis,
                sites,
                request.envelope.unwrap_or_default().controls(settings),
                super::extended::family(reference),
            )
            .map(Self::Extended);
        }
        if let Some(family) = reference.family() {
            return crate::model::spin::Surface::new(
                ctx,
                mol,
                basis,
                sites,
                analytic::wide::DirectionalSettings {
                    value: analytic::wide::Settings {
                        tolerance: settings.tolerance,
                        max_rounds: settings.max_rounds,
                    },
                    derivative_tolerance: settings.derivative_tolerance,
                },
                family,
            )
            .map(Self::Spin);
        }
        Ok(match projector {
            Projector::AnalyticAngularExtended => unreachable!("dispatched above"),
            Projector::ReferenceQuadrature => Self::Reference(crate::model::Surface::new(
                ctx,
                mol,
                basis,
                sites,
                settings.native(),
            )?),
            Projector::AnalyticAngular => Self::Analytic(crate::model::analytic::Surface::new(
                ctx,
                mol,
                basis,
                sites,
                analytic::DirectionalSettings {
                    value: analytic::Settings {
                        tolerance: settings.tolerance,
                        max_rounds: settings.max_rounds,
                    },
                    derivative_tolerance: settings.derivative_tolerance,
                },
            )?),
            Projector::AnalyticAngularWide => {
                Self::Wide(crate::model::analytic::wide::Surface::new(
                    ctx,
                    mol,
                    basis,
                    sites,
                    analytic::wide::DirectionalSettings {
                        value: analytic::wide::Settings {
                            tolerance: settings.tolerance,
                            max_rounds: settings.max_rounds,
                        },
                        derivative_tolerance: settings.derivative_tolerance,
                    },
                )?)
            }
        })
    }

    pub(super) fn evaluate<'ctx>(&self, ctx: &'ctx Ctx, mol: &Molecule) -> Result<State<'ctx>> {
        match self {
            Self::Reference(s) => s.evaluate(ctx, mol).map(State::Reference),
            Self::Analytic(s) => s.evaluate(ctx, mol).map(State::Analytic),
            Self::Wide(s) => s.evaluate(ctx, mol).map(State::Analytic),
            Self::Spin(s) => s.evaluate(ctx, mol).map(State::Spin),
            Self::Extended(s) => s.evaluate(ctx, mol).map(State::Extended),
        }
    }

    pub(super) fn optimize<'ctx>(
        &self,
        ctx: &'ctx Ctx,
        mol: &Molecule,
        settings: Settings,
        constraints: &[Constraint],
    ) -> Result<Optimization<'ctx>> {
        Ok(match self {
            Self::Extended(s) => {
                let got = s.optimize(ctx, mol, settings, constraints)?;
                Optimization {
                    optimization: got.optimization,
                    final_state: State::Extended(got.final_state),
                }
            }
            Self::Reference(s) => {
                let got = s.optimize(ctx, mol, settings, constraints)?;
                Optimization {
                    optimization: got.optimization,
                    final_state: State::Reference(got.final_state),
                }
            }
            Self::Analytic(s) => {
                let got = s.optimize(ctx, mol, settings, constraints)?;
                Optimization {
                    optimization: got.optimization,
                    final_state: State::Analytic(got.final_state),
                }
            }
            Self::Wide(s) => {
                let got = s.optimize(ctx, mol, settings, constraints)?;
                Optimization {
                    optimization: got.optimization,
                    final_state: State::Analytic(got.final_state),
                }
            }
            Self::Spin(s) => {
                let got = s.optimize(ctx, mol, settings, constraints)?;
                Optimization {
                    optimization: got.optimization,
                    final_state: State::Spin(got.final_state),
                }
            }
        })
    }
}

impl State<'_> {
    pub(super) fn output(self, molecule: Molecule, optimization: Option<Value>) -> Output {
        match self {
            Self::Extended(state) => super::extended::output(state, molecule, optimization),
            Self::Reference(state) => Output::new(molecule, state, optimization),
            Self::Spin(state) => super::spin::output(state, molecule, optimization),
            Self::Analytic(state) => {
                let forces = state.forces();
                let h = state.reference.model.hamiltonian;
                Output {
                    envelope: None,
                    molecule,
                    energy_hartree: state.reference.scf.energy_total,
                    gradient_hartree_per_bohr: state.gradient,
                    forces_hartree_per_bohr: forces,
                    effective_charges: h.effective_charges,
                    removed_core_electrons: h.removed_core_electrons,
                    valence_occupation: [h.occupation.alpha, h.occupation.beta],
                    scf_budget: state.reference.scf.budget,
                    value_refinement: state
                        .reference
                        .model
                        .refinement
                        .into_iter()
                        .map(|r| {
                            SelectedReport::Analytic(RadialReport {
                                atom: r.atom,
                                radial_order: r.radial_order,
                                comparison_order: r.comparison_order,
                                changes: r.value,
                            })
                        })
                        .collect(),
                    derivative_refinement: state
                        .refinement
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
                        .collect(),
                    energy_consistency_change_hartree: state.energy_consistency_change,
                    optimization,
                }
            }
        }
    }
}

pub(super) struct RadialReport {
    pub(super) atom: usize,
    pub(super) radial_order: usize,
    pub(super) comparison_order: usize,
    pub(super) changes: analytic::Changes,
}

impl Serialize for RadialReport {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Fields<'a> {
            atom: usize,
            radial_order: usize,
            radial_comparison_order: usize,
            radial_change: f64,
            radial_change_sum: f64,
            terms: Terms<'a>,
        }
        struct Terms<'a>(&'a [analytic::TermChange]);
        impl Serialize for Terms<'_> {
            fn serialize<S: Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                #[derive(Serialize)]
                struct Evidence {
                    l: u32,
                    term_index: usize,
                    radial_change: f64,
                }
                let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                for t in self.0 {
                    seq.serialize_element(&Evidence {
                        l: t.l,
                        term_index: t.term_index,
                        radial_change: t.change,
                    })?;
                }
                seq.end()
            }
        }
        Fields {
            atom: self.atom,
            radial_order: self.radial_order,
            radial_comparison_order: self.comparison_order,
            radial_change: self.changes.net,
            radial_change_sum: self.changes.term_sum,
            terms: Terms(&self.changes.terms),
        }
        .serialize(serializer)
    }
}
