use super::{
    Input, OMISSION, WARNING, config,
    exports::{Plan, Reference},
    sites,
};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::{Severity, Warning},
    hash::content_hash,
    schema::{
        ecp::{EcpChanges, EcpGradient, EcpKs, EcpPlan, EcpRefinement, EcpResult, EcpTermChange},
        error_term::Budget,
        job::JobSpec,
        result::{CalcResult, Energies, GradientBlock},
    },
};
use qemicore_ints::relativistic::semilocal::analytic;
use qemicore_scf::{
    grad::autodiff::analytic_model::DerivativeRefinement,
    model::{
        self,
        extended::{self, gradient},
    },
    rhf::analytic_model::ModelRhfResult,
};

pub(super) fn run(ctx: &Ctx, spec: &JobSpec, input: &Input, result: &mut CalcResult) -> Result<()> {
    if super::resource::requested(spec) {
        return super::resource::run(ctx, spec, input, result);
    }
    if super::frequencies::requested(spec) {
        super::frequencies::run(ctx, spec, input, result)?;
        if !super::ks::requested(spec) {
            warnings(result);
        }
        return ctx.check_cancelled();
    }
    if super::ks::requested(spec) {
        return super::ks::run(ctx, spec, input, result);
    }
    if super::correlation::requested(spec) || super::multireference::requested(spec) {
        return correlated(ctx, spec, input, result);
    }
    let pair = &input.pair;
    let sites = sites(pair);
    let (mol, basis) = (pair.molecule(), pair.basis());
    if spec.task.prop == "gradient" {
        let controls = gradient::Settings {
            envelope: super::ENVELOPE,
            ..Default::default()
        };
        match spec.method.method.as_str() {
            "ECP-RHF" => {
                let state = gradient::rhf(ctx, mol, basis, &sites, controls)?.result;
                record(&input.identity, result, &state.reference)?;
                record_gradient(
                    result,
                    &state.gradient,
                    &state.refinement,
                    &state.energy_consistency_change,
                );
            }
            "ECP-UHF" => {
                let state = gradient::uhf(ctx, mol, basis, &sites, controls)?.result;
                record(&input.identity, result, &state.reference)?;
                record_gradient(
                    result,
                    &state.gradient,
                    &state.refinement,
                    &state.energy_consistency_change,
                );
            }
            _ => {
                let state =
                    gradient::rohf(ctx, mol, basis, &sites, controls, config::rohf(spec))?.result;
                record(&input.identity, result, &state.reference)?;
                record_gradient(
                    result,
                    &state.gradient,
                    &state.refinement,
                    &state.energy_consistency_change,
                );
            }
        }
    } else {
        let settings = config::settings(spec);
        // Opt-in, and after the reference is recorded: the analysis reads the
        // converged state and changes nothing the energy job reports.
        let analysis = config::stability(spec);
        let (exports, identity) = (&input.exports, &input.identity);
        match spec.method.method.as_str() {
            "ECP-RHF" => {
                let state = extended::run_rhf(ctx, mol, basis, &sites, settings)?.result;
                record_energy(ctx, spec, pair, exports, identity, result, &state)?;
                if let Some((family, controls)) = analysis {
                    let report =
                        extended::stability::rhf(ctx, mol, basis, &state, settings, controls)?;
                    record_stability(result, &report, family, controls)?;
                }
            }
            "ECP-UHF" => {
                let state = extended::run_uhf(ctx, mol, basis, &sites, settings)?.result;
                record_energy(ctx, spec, pair, exports, identity, result, &state)?;
                if let Some((family, controls)) = analysis {
                    let report = extended::stability::uhf(ctx, mol, basis, &state, controls)?;
                    record_stability(result, &report, family, controls)?;
                }
            }
            _ => {
                let state =
                    extended::run_rohf(ctx, mol, basis, &sites, settings, config::rohf(spec))?
                        .result;
                record_energy(ctx, spec, pair, exports, identity, result, &state)?;
                if let Some((family, controls)) = analysis {
                    let report = extended::stability::rohf(ctx, mol, basis, &state, controls)?;
                    record_stability(result, &report, family, controls)?;
                }
            }
        }
    }
    warnings(result);
    ctx.check_cancelled()
}

/// A correlated or multireference energy on the paired reference.
fn correlated(ctx: &Ctx, spec: &JobSpec, input: &Input, result: &mut CalcResult) -> Result<()> {
    let reference = super::correlation::Reference::Paired(config::settings(spec));
    let (pair, plan) = (&input.pair, &input.identity);
    if super::numerical::requested(spec) {
        super::numerical::run(ctx, spec, pair, plan, reference, result)?;
    } else if super::correlation::requested(spec) {
        super::correlation::run(ctx, spec, pair, plan, reference, result)?;
    } else {
        super::multireference::run(ctx, spec, pair, plan, reference, result)?;
    }
    warnings(result);
    ctx.check_cancelled()
}

/// Publish the analysis that just ran: the block, the flag that says it ran,
/// and the warning its status calls for. The energy is not touched.
pub(super) fn record_stability(
    result: &mut CalcResult,
    report: &qemicore_scf::stability::Report,
    family: crate::x2c::stability::Family,
    settings: qemicore_scf::stability::StabilitySettings,
) -> Result<()> {
    let block = crate::x2c::stability::evidence(report, family, settings)?;
    if let Some(warning) = crate::x2c::stability::warning(&block, "ecp") {
        result.warnings.push(warning);
    }
    let metadata = result.ecp.as_mut().expect("recorded native reference");
    metadata.stability_analyzed = true;
    metadata.stability = Some(block);
    Ok(())
}

pub(super) fn warnings(result: &mut CalcResult) {
    result.unc.omitted.push(OMISSION.into());
    result.warnings.push(Warning {
        code: WARNING.into(),
        severity: Severity::Warning,
        stage: "ecp".into(),
        message: OMISSION.into(),
    });
}

pub(super) fn record_state(
    plan: &EcpPlan,
    result: &mut CalcResult,
    state: &crate::model::extended::State<'_>,
) -> Result<()> {
    use crate::model::{extended::State, spin};
    match state {
        State::Rhf(s) => {
            record(plan, result, &s.reference)?;
            record_gradient(
                result,
                &s.gradient,
                &s.refinement,
                &s.energy_consistency_change,
            );
        }
        State::Spin(spin::State::Uhf(s)) => {
            record(plan, result, &s.reference)?;
            record_gradient(
                result,
                &s.gradient,
                &s.refinement,
                &s.energy_consistency_change,
            );
        }
        State::Spin(spin::State::Rohf(s)) => {
            record(plan, result, &s.reference)?;
            record_gradient(
                result,
                &s.gradient,
                &s.refinement,
                &s.energy_consistency_change,
            );
        }
    }
    Ok(())
}

pub(super) struct Summary<'a> {
    total: f64,
    ion: f64,
    iterations: u32,
    residual: f64,
    budget: &'a Budget,
    spin: Option<(f64, f64)>,
}
pub(super) fn record_ks(
    plan: &EcpPlan,
    result: &mut CalcResult,
    got: &qemicore_dft::ecp::DftState<'_>,
) -> Result<()> {
    record_ks_state(
        plan,
        result,
        &got.state,
        EcpKs {
            grid_points: got.points,
            integrated_electrons: got.integrated_electrons,
            xc_energy: got.xc_energy,
        },
        got.uncertainty_omission,
    )
}

pub(super) fn record_ks_moments(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    exports: &Plan,
    result: &mut CalcResult,
    state: &model::ks::KohnSham<'_>,
) -> Result<()> {
    super::properties::record(ctx, spec, pair, result, || state.density())?;
    super::exports::record(ctx, exports, pair, || state.reference())
}

pub(super) fn record_ks_gradient(
    plan: &EcpPlan,
    result: &mut CalcResult,
    got: &qemicore_dft::ecp::gradient::DftGradient<'_>,
) -> Result<()> {
    record_ks_state(
        plan,
        result,
        &got.state.reference,
        EcpKs {
            grid_points: got.points,
            integrated_electrons: got.integrated_electrons,
            xc_energy: got.xc_energy,
        },
        got.uncertainty_omission,
    )?;
    record_gradient(
        result,
        &got.state.gradient,
        &got.state.refinement,
        &got.state.energy_consistency_change,
    );
    Ok(())
}

pub(super) fn record_ks_state(
    plan: &EcpPlan,
    result: &mut CalcResult,
    state: &model::ks::KohnSham<'_>,
    diagnostics: EcpKs,
    omission: &str,
) -> Result<()> {
    record(plan, result, state)?;
    result.ecp.as_mut().expect("recorded KS reference").ks = Some(diagnostics);
    result.unc.omitted.push(omission.into());
    result.warnings.push(Warning {
        code: WARNING.into(),
        severity: Severity::Warning,
        stage: "ecp/ks".into(),
        message: omission.into(),
    });
    Ok(())
}

pub(super) trait State {
    fn summary(&self) -> Summary<'_>;
    fn model(&self) -> &analytic::Terms;
    fn density(&self) -> qemicore_tensor::dense::Matrix<f64>;
    /// The valence orbitals and densities a cube or Molden export borrows.
    fn reference(&self) -> Reference<'_>;
}
impl State for model::ks::KohnSham<'_> {
    fn density(&self) -> qemicore_tensor::dense::Matrix<f64> {
        sum_density(&self.alpha().density, &self.beta().density)
    }
    fn reference(&self) -> Reference<'_> {
        if self.spin() == model::ks::Spin::Unrestricted {
            Reference::unrestricted(self.alpha(), self.beta())
        } else {
            Reference::paired(self.alpha(), self.beta())
        }
    }
    fn summary(&self) -> Summary<'_> {
        Summary {
            total: self.energy_total(),
            ion: self.energy_ion(),
            iterations: self.iterations(),
            residual: self.residual(),
            budget: self.budget(),
            spin: (self.spin() == model::ks::Spin::Unrestricted)
                .then(|| (self.s_squared(), self.s_squared_exact())),
        }
    }
    fn model(&self) -> &analytic::Terms {
        self.model()
    }
}
impl State for ModelRhfResult {
    fn density(&self) -> qemicore_tensor::dense::Matrix<f64> {
        self.scf.density.clone()
    }
    fn reference(&self) -> Reference<'_> {
        Reference::closed(
            &self.scf.coefficients,
            &self.scf.orbital_energies,
            self.scf.n_occupied,
            &self.scf.density,
        )
    }
    fn summary(&self) -> Summary<'_> {
        Summary {
            total: self.scf.energy_total,
            ion: self.scf.energy_nuclear,
            iterations: self.scf.iterations,
            residual: self.scf.residual,
            budget: &self.scf.budget,
            spin: None,
        }
    }
    fn model(&self) -> &analytic::Terms {
        &self.model
    }
}
impl State for model::Uhf<'_> {
    fn density(&self) -> qemicore_tensor::dense::Matrix<f64> {
        sum_density(&self.alpha().density, &self.beta().density)
    }
    fn reference(&self) -> Reference<'_> {
        Reference::unrestricted(self.alpha(), self.beta())
    }
    fn summary(&self) -> Summary<'_> {
        Summary {
            total: self.energy_total(),
            ion: self.energy_ion(),
            iterations: self.iterations(),
            residual: self.residual(),
            budget: self.budget(),
            spin: Some((self.s_squared(), self.s_squared_exact())),
        }
    }
    fn model(&self) -> &analytic::Terms {
        self.model()
    }
}
impl State for model::Rohf<'_> {
    fn density(&self) -> qemicore_tensor::dense::Matrix<f64> {
        sum_density(self.density_alpha(), self.density_beta())
    }
    fn reference(&self) -> Reference<'_> {
        let occupation = self.occupation();
        Reference::restricted_open(
            self.coefficients(),
            self.effective_orbital_energies(),
            [occupation.alpha, occupation.beta],
            self.density_alpha(),
            self.density_beta(),
        )
    }
    fn summary(&self) -> Summary<'_> {
        Summary {
            total: self.energy_total(),
            ion: self.energy_ion(),
            iterations: self.iterations(),
            residual: self.residual(),
            budget: self.budget(),
            spin: Some((self.s_squared(), self.s_squared())),
        }
    }
    fn model(&self) -> &analytic::Terms {
        self.model()
    }
}

fn sum_density(
    a: &qemicore_tensor::dense::Matrix<f64>,
    b: &qemicore_tensor::dense::Matrix<f64>,
) -> qemicore_tensor::dense::Matrix<f64> {
    let mut total = a.clone();
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            total.set(i, j, a.get(i, j) + b.get(i, j));
        }
    }
    total
}

/// Record a single-point HF reference and whatever the job asked of it: one
/// electric moment, the static polarizability or the cube/Molden files.
/// Shared by both ECP models; `exports` is the job's admitted file plan.
pub(super) fn record_energy(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    exports: &Plan,
    plan: &EcpPlan,
    result: &mut CalcResult,
    state: &impl State,
) -> Result<()> {
    record(plan, result, state)?;
    super::properties::record(ctx, spec, pair, result, || state.density())?;
    let model = &state.model().hamiltonian;
    super::polarizability::record(ctx, spec, pair, result, model, || state.reference())?;
    super::exports::record(ctx, exports, pair, || state.reference())
}

fn record(plan: &EcpPlan, result: &mut CalcResult, state: &impl State) -> Result<()> {
    let summary = state.summary();
    let model = state.model();
    let h = &model.hamiltonian;
    let refinement: Vec<_> = model
        .refinement
        .iter()
        .map(|r| EcpRefinement {
            atom: r.atom,
            radial_order: r.radial_order,
            comparison_order: r.comparison_order,
            changes: changes(&r.value),
        })
        .collect();
    let hamiltonian_hash = content_hash(
        &(
            plan,
            h.attraction.rows(),
            h.attraction.cols(),
            h.attraction.as_slice(),
            h.nuclear_repulsion,
            &refinement,
        ),
        "paired-ecp-hamiltonian/1",
    )?
    .to_string();
    result.ecp = Some(EcpResult {
        resource: None,
        frequencies: None,
        ks: None,
        plan: plan.clone(),
        hamiltonian_hash,
        refinement,
        gradient: None,
        optimization: None,
        dipole: None,
        quadrupole: None,
        octupole: None,
        hexadecapole: None,
        polarizability: None,
        stability_analyzed: false,
        stability: None,
        physical_accuracy_certified: false,
    });
    result.energy = Energies {
        total: summary.total,
        scf: summary.total,
        nuclear: summary.ion,
        correlation: None,
    };
    result.diag.iterations = summary.iterations;
    result.diag.residual = summary.residual;
    if let Some((actual, exact)) = summary.spin {
        result.diag.s_squared = Some(actual);
        result.diag.s_squared_exact = Some(exact);
        if actual - exact > 0.1 {
            result.warnings.push(Warning {code: "SPIN_CONTAMINATION".into(), severity: Severity::Warning,
                stage: "ecp".into(), message: format!("Valence determinant S^2={actual:.8}, requested pure-spin value={exact:.8}; spin purity and stability are not certified")});
        }
    }
    result.unc = summary.budget.clone();
    Ok(())
}

pub(super) fn changes(value: &analytic::Changes) -> EcpChanges {
    EcpChanges {
        net: value.net,
        term_sum: value.term_sum,
        terms: value
            .terms
            .iter()
            .map(|t| EcpTermChange {
                l: t.l,
                term_index: t.term_index,
                change: t.change,
            })
            .collect(),
    }
}

pub(super) fn record_uhf(
    plan: &EcpPlan,
    result: &mut CalcResult,
    state: &model::Uhf<'_>,
) -> Result<()> {
    record(plan, result, state)
}

pub(super) fn record_rhf(
    plan: &EcpPlan,
    result: &mut CalcResult,
    state: &ModelRhfResult,
) -> Result<()> {
    record(plan, result, state)
}

pub(super) fn record_rohf(
    plan: &EcpPlan,
    result: &mut CalcResult,
    state: &model::Rohf<'_>,
) -> Result<()> {
    record(plan, result, state)
}

pub(super) fn record_gradient(
    result: &mut CalcResult,
    components: &[[f64; 3]],
    refinement: &[[Vec<DerivativeRefinement>; 3]],
    consistency: &[[f64; 3]],
) {
    let convention = if result.ecp.as_ref().is_some_and(|e| e.plan.ks.is_some()) {
        super::ks::GRADIENT_CONVENTION
    } else {
        "native-paired-hf-stationary-finest-mesh/1"
    };
    result.gradient = Some(GradientBlock {
        charges: None,
        learned: None,
        retained: None,
        components: components.to_vec(),
        method: "analytic".into(),
        step: None,
        max_component: components
            .iter()
            .flatten()
            .map(|x| x.abs())
            .fold(0., f64::max),
        net: std::array::from_fn(|axis| components.iter().map(|g| g[axis]).sum()),
    });
    result
        .ecp
        .as_mut()
        .expect("recorded native reference")
        .gradient = Some(EcpGradient {
        convention: convention.into(),
        energy_consistency_change: consistency.to_vec(),
        refinement: refinement
            .iter()
            .map(|axes| {
                std::array::from_fn(|axis| {
                    axes[axis]
                        .iter()
                        .map(|r| EcpRefinement {
                            atom: r.atom,
                            radial_order: r.radial_order,
                            comparison_order: r.comparison_order,
                            changes: changes(&r.changes),
                        })
                        .collect()
                })
            })
            .collect(),
    });
}
