//! No conversion to molecular references or reconstruction of legacy ERIs.
use super::{
    Input, config, exports, invalid,
    properties::{self, Density},
    reference, response,
};
use qemicore_common::schema::interaction::{InteractionInfo, InteractionProperties};
use qemicore_common::{
    Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::result::{CalcResult, CorrelationInfo, Energies, FnoBlock},
    units::Energy,
};
use qemicore_corr::mp2::{self, operators};
use qemicore_scf::{finite_basis as fb, stability::Report};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron};

pub(super) struct Frame {
    pub coefficients: Matrix<f64>,
    pub orbital_energies: Vec<f64>,
    pub overlap: Matrix<f64>,
    pub core: Matrix<f64>,
    pub nuclear: f64,
    pub kind: &'static str,
    pub properties: InteractionProperties,
    pub exports: exports::Owned,
}

struct State {
    coefficients: Matrix<f64>,
    orbital_energies: Vec<f64>,
    properties: InteractionProperties,
}

pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    provider: &dyn TwoElectron<Value = f64>,
    bytes: u64,
    source: &InteractionInfo,
    result: &mut CalcResult,
    output_ctx: &Ctx,
) -> Result<Frame> {
    let reference = reference::run(ctx, input, provider, bytes)?;
    let solved_response = if response::requested(&input.spec) {
        Some(response::run(ctx, input, provider, bytes, &reference)?)
    } else {
        None
    };
    let reference::Reference {
        overlap,
        core,
        nuclear,
        state,
    } = reference;
    // Borrow the actual full state before correlation/resource consumers move
    // it or discard UHF beta orbitals. No extra molecular SCF is performed.
    let exports = exports::render(output_ctx, input, &state)?;
    let h = fb::Hamiltonian {
        overlap: &overlap,
        core: &core,
        interaction: provider,
        constant: Energy::hartree(nuclear),
    };
    let settings = config::settings(&input.resolved, bytes);
    let kind = match &state {
        reference::State::Restricted(_) => "restricted",
        reference::State::Unrestricted(_) => "alpha",
        reference::State::Rohf(_) => "rohf",
    };
    let mut state = match state {
        reference::State::Restricted(state) => {
            restricted(ctx, input, h, settings, source, result, *state)?
        }
        reference::State::Unrestricted(state) => {
            unrestricted(ctx, input, h, settings, source, result, *state)?
        }
        reference::State::Rohf(state) => {
            let state = *state;
            result.energy = energies(state.energy_total, nuclear);
            result.unc = state.budget;
            result.diag.iterations = state.iterations;
            result.diag.residual = state.residual;
            frontier(result, &state.orbital_energies, state.occupation.alpha);
            stability(
                result,
                state.stability.as_ref(),
                settings.stability.threshold,
            );
            let properties = properties::attach(
                ctx,
                input,
                source,
                &overlap,
                Density::Spins(&state.density_alpha, &state.density_beta, "rohf"),
                None,
                result,
            )?;
            State {
                coefficients: state.coefficients,
                orbital_energies: state.orbital_energies,
                properties,
            }
        }
    };
    if let Some(solved) = solved_response {
        response::attach(ctx, input, source, &mut state.properties, result, solved)?;
    }
    ctx.check_cancelled()?;
    if !result.energy.total.is_finite() {
        return Err(invalid("nonfinite total shared-interaction energy"));
    }
    Ok(Frame {
        coefficients: state.coefficients,
        orbital_energies: state.orbital_energies,
        properties: state.properties,
        overlap,
        core,
        nuclear,
        kind,
        exports,
    })
}

fn energies(total: f64, nuclear: f64) -> Energies {
    Energies {
        total,
        scf: total,
        nuclear,
        correlation: None,
    }
}

fn frontier(result: &mut CalcResult, energies: &[f64], occupied: usize) {
    result.diag.homo = occupied
        .checked_sub(1)
        .and_then(|i| energies.get(i))
        .copied();
    result.diag.lumo = energies.get(occupied).copied();
}

fn controls(input: &Input<'_>, settings: fb::Settings) -> operators::Settings {
    operators::Settings {
        mp2: mp2::Mp2Settings {
            frozen_core: Some(input.resolved.frozen_core),
            fno_threshold: input.resolved.fno_threshold,
        },
        provider_workspace_bytes: settings.provider_workspace_bytes,
    }
}

fn restricted(
    ctx: &Ctx,
    input: &Input<'_>,
    h: fb::Hamiltonian<'_>,
    settings: fb::Settings,
    source: &InteractionInfo,
    result: &mut CalcResult,
    state: fb::RhfResult,
) -> Result<State> {
    result.energy = energies(state.energy_total, h.constant.as_hartree());
    result.diag.iterations = state.iterations;
    result.diag.residual = state.residual;
    frontier(result, &state.orbital_energies, state.n_occupied);
    stability(
        result,
        state.stability.as_ref(),
        settings.stability.threshold,
    );
    result.unc = state.budget;
    if input.spec.method.method == "MP2" {
        let reference = mp2::Reference {
            coefficients: &state.coefficients,
            orbital_energies: &state.orbital_energies,
            occupied: state.n_occupied,
        };
        correlated(
            result,
            operators::run_restricted(ctx, h.interaction, reference, controls(input, settings))?,
        );
    }
    let properties = properties::attach(
        ctx,
        input,
        source,
        h.overlap,
        Density::Restricted(&state.density),
        Some((&state.coefficients, state.n_occupied)),
        result,
    )?;
    Ok(State {
        coefficients: state.coefficients,
        orbital_energies: state.orbital_energies,
        properties,
    })
}

fn unrestricted(
    ctx: &Ctx,
    input: &Input<'_>,
    h: fb::Hamiltonian<'_>,
    settings: fb::Settings,
    source: &InteractionInfo,
    result: &mut CalcResult,
    state: fb::UhfResult,
) -> Result<State> {
    result.energy = energies(state.energy_total, h.constant.as_hartree());
    result.diag.iterations = state.iterations;
    result.diag.residual = state.residual;
    result.diag.s_squared = Some(state.s_squared);
    result.diag.s_squared_exact = Some(state.s_squared_exact);
    let channels = [&state.alpha, &state.beta];
    result.diag.homo = channels
        .iter()
        .filter_map(|s| {
            s.n_occupied
                .checked_sub(1)
                .and_then(|i| s.orbital_energies.get(i))
        })
        .copied()
        .reduce(f64::max);
    result.diag.lumo = channels
        .iter()
        .filter_map(|s| s.orbital_energies.get(s.n_occupied))
        .copied()
        .reduce(f64::min);
    stability(
        result,
        state.stability.as_ref(),
        settings.stability.threshold,
    );
    result.unc = state.budget;
    if input.spec.method.method == "MP2" {
        let alpha = mp2::Reference {
            coefficients: &state.alpha.coefficients,
            orbital_energies: &state.alpha.orbital_energies,
            occupied: state.alpha.n_occupied,
        };
        let beta = mp2::Reference {
            coefficients: &state.beta.coefficients,
            orbital_energies: &state.beta.orbital_energies,
            occupied: state.beta.n_occupied,
        };
        correlated(
            result,
            operators::run_unrestricted(
                ctx,
                h.interaction,
                alpha,
                beta,
                controls(input, settings),
            )?,
        );
    }
    let properties = properties::attach(
        ctx,
        input,
        source,
        h.overlap,
        Density::Spins(&state.alpha.density, &state.beta.density, "unrestricted"),
        None,
        result,
    )?;
    Ok(State {
        coefficients: state.alpha.coefficients,
        orbital_energies: state.alpha.orbital_energies,
        properties,
    })
}

fn correlated(result: &mut CalcResult, value: mp2::Mp2Result) {
    result.energy.correlation = Some(value.correlation);
    result.energy.total += value.correlation;
    result.unc.terms.extend(value.budget.terms);
    result.unc.omitted.extend(value.budget.omitted);
    result.correlation = Some(CorrelationInfo {
        frozen_core: value.frozen_core,
        same_spin: value.same_spin,
        opposite_spin: value.opposite_spin,
        smallest_denominator: value.smallest_denominator,
        no_pairs: !value.has_pairs,
        fno: value.fno.map(|f| FnoBlock {
            threshold: f.threshold,
            kept: f.kept,
            discarded: f.discarded,
            discarded_occupation: f.discarded_occupation,
            full_correlation: f.full_correlation,
            correction: f.correction,
        }),
        f12: None,
        variant: None,
        double_hybrid: None,
    });
}

fn stability(result: &mut CalcResult, report: Option<&Report>, threshold: f64) {
    if let Some(report) = report {
        if report.is_unstable(threshold) {
            let (class, lowest) = report.worst();
            result.warnings.push(Warning { code: "SCF_UNSTABLE".into(), severity: Severity::Warning, stage: "scf".into(),
                message: format!("Retained-interaction reference has a negative {class} curvature {lowest:e}; stationarity is not a minimum certificate.") });
        } else if report.follows > 0 {
            result.warnings.push(Warning {
                code: "SCF_FOLLOWED_INSTABILITY".into(),
                severity: Severity::Info,
                stage: "scf".into(),
                message: format!(
                    "Followed {} instability directions using the retained interaction.",
                    report.follows
                ),
            });
        }
    }
}
