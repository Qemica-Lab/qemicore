//! Canonical controls and conservative shape-only admission.
use super::{Energy, InteractionSpec, JobSpec, PARSER_BYTES, Result, fb, invalid, thc};
use qemicore_common::schema::job::{EncodingSpec, EngineSpec, MethodSpec, TaskSpec};

pub(super) fn provider(spec: &InteractionSpec) -> Result<InteractionSpec> {
    if let InteractionSpec::Automatic { family } = spec {
        return Ok(InteractionSpec::Automatic {
            family: super::family_config::resolve(family)?.spec().clone(),
        });
    }
    let threshold = match spec {
        InteractionSpec::Automatic { .. } => unreachable!("handled above"),
        InteractionSpec::Spectral {
            cholesky_threshold, ..
        }
        | InteractionSpec::Thc {
            cholesky_threshold, ..
        } => *cholesky_threshold,
    };
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(invalid(
            "positive finite source Cholesky threshold required",
        ));
    }
    match spec {
        InteractionSpec::Automatic { .. } => unreachable!("handled above"),
        InteractionSpec::Spectral {
            spectral_threshold, ..
        } => {
            if !spectral_threshold.is_finite() || *spectral_threshold < 0.0 {
                return Err(invalid("finite nonnegative spectral threshold required"));
            }
            Ok(InteractionSpec::Spectral {
                cholesky_threshold: threshold,
                spectral_threshold: if *spectral_threshold == 0.0 {
                    0.0
                } else {
                    *spectral_threshold
                },
            })
        }
        InteractionSpec::Thc {
            rank,
            replacement_target_ha,
            ..
        } => {
            if *rank == 0 {
                return Err(invalid("positive THC rank required"));
            }
            let s = fit_settings(spec)?;
            if replacement_target_ha
                .is_some_and(|v| !v.as_hartree().is_finite() || v.as_hartree() <= 0.)
            {
                return Err(invalid(
                    "positive finite THC replacement allowance required",
                ));
            }
            Ok(InteractionSpec::Thc {
                cholesky_threshold: threshold,
                rank: *rank,
                replacement_target_ha: *replacement_target_ha,
                objective: Some(
                    match s.objective {
                        thc::Objective::Factors => "factors",
                        thc::Objective::Integrals => "integrals",
                    }
                    .into(),
                ),
                max_iterations: Some(s.max_iterations),
                residual_target: Some(s.residual_target),
                gradient_tolerance: Some(s.gradient_tolerance),
                metric_cutoff: Some(s.metric_cutoff),
            })
        }
    }
}

pub(super) fn rank_controls(
    spec: &InteractionSpec,
    n: usize,
) -> Result<Option<thc::rank::Controls>> {
    let InteractionSpec::Thc {
        rank,
        replacement_target_ha: Some(target),
        ..
    } = spec
    else {
        return Ok(None);
    };
    let controls = thc::rank::Controls {
        min_rank: n,
        max_rank: *rank,
        replacement_target: *target,
        fit: fit_settings(spec)?,
    };
    // Validate the interval/allowance before source work or cache access.
    thc::rank::workspace_bytes(n, 1, controls)?;
    Ok(Some(controls))
}

pub(super) fn fit_settings(spec: &InteractionSpec) -> Result<thc::Settings> {
    let InteractionSpec::Thc {
        objective,
        max_iterations,
        residual_target,
        gradient_tolerance,
        metric_cutoff,
        ..
    } = spec
    else {
        return Err(invalid("THC settings require a THC interaction"));
    };
    let d = thc::Settings::default();
    thc::Settings {
        objective: match objective
            .as_deref()
            .unwrap_or("factors")
            .to_ascii_lowercase()
            .as_str()
        {
            "factors" => thc::Objective::Factors,
            "integrals" => thc::Objective::Integrals,
            _ => return Err(invalid("THC objective must be factors or integrals")),
        },
        max_iterations: max_iterations.unwrap_or(d.max_iterations),
        residual_target: residual_target.unwrap_or(d.residual_target),
        gradient_tolerance: gradient_tolerance.unwrap_or(d.gradient_tolerance),
        metric_cutoff: metric_cutoff.unwrap_or(d.metric_cutoff),
    }
    .validate()
}

pub(super) fn resolve(spec: &JobSpec) -> Result<(JobSpec, crate::settings::Resolved)> {
    validate_request(spec)?;
    let interaction = provider(
        spec.engine
            .interaction
            .as_ref()
            .ok_or_else(|| invalid("missing interaction"))?,
    )?;
    let mut surrogate = spec.clone();
    surrogate.engine.interaction = None;
    surrogate.engine.rohf_convention = None;
    surrogate.engine.guess = Some("core".into());
    surrogate.engine.fock = Some("dense".into());
    surrogate.method.basis = qemicore_basis::library::canonical_name(&spec.method.basis)?.into();
    surrogate.method.method = spec.method.method.to_ascii_uppercase();
    surrogate.task.prop = spec.task.prop.to_ascii_lowercase();
    // Resolve the retained numerical default before the ordinary surrogate
    // (which has no retained provider) could select an analytic HF gradient.
    if ["gradient", "optimize", "frequencies"].contains(&surrogate.task.prop.as_str()) {
        surrogate.task.step = Some(
            spec.task
                .step
                .unwrap_or(qemicore_scf::grad::numerical::DEFAULT_STEP),
        );
    }
    if surrogate.task.prop == "resource" {
        surrogate.engine.cholesky_threshold = Some(match &interaction {
            InteractionSpec::Automatic { family } => family.cholesky_threshold,
            InteractionSpec::Spectral {
                cholesky_threshold, ..
            }
            | InteractionSpec::Thc {
                cholesky_threshold, ..
            } => *cholesky_threshold,
        });
    }
    let mut resolved = resolve_surrogate(spec, surrogate)?;
    let mut out = resolved.spec.clone();
    out.engine.fock = None;
    out.engine.cholesky_threshold = None;
    out.engine.interaction = Some(interaction);
    if out.method.method == "ROHF" {
        let convention = spec
            .engine
            .rohf_convention
            .as_deref()
            .unwrap_or("roothaan")
            .to_ascii_lowercase();
        if !["roothaan", "davidson"].contains(&convention.as_str()) {
            return Err(invalid("ROHF convention must be roothaan or davidson"));
        }
        out.engine.rohf_convention = Some(convention);
    } else if spec.engine.rohf_convention.is_some() {
        return Err(invalid("ROHF convention requires method ROHF"));
    }
    super::nuclear_energy::canonical_optimization_constraints(spec, &mut out, &mut resolved)?;
    Ok((out, resolved))
}

fn resolve_surrogate(spec: &JobSpec, mut surrogate: JobSpec) -> Result<crate::settings::Resolved> {
    // Validate the real provider route first. An ordinary surrogate has no THC
    // fit and must not be passed off as an ordinary enclosed THC request.
    let enclosed = crate::resource_active_bound::resolve(spec)?;
    if enclosed {
        let a = surrogate
            .task
            .active_space
            .as_mut()
            .expect("validated enclosure");
        a.diagnostic = None;
        a.construction = None;
    }
    let mut resolved = crate::settings::resolve(&surrogate)?;
    if enclosed {
        let a = resolved.active_space.as_mut().expect("resolved selection");
        a.enclosed = true;
        a.hermitian = true;
        let a = resolved
            .spec
            .task
            .active_space
            .as_mut()
            .expect("canonical selection");
        a.diagnostic = Some("enclosed".into());
        a.construction = Some("enclosed-hermitian".into());
    }
    Ok(resolved)
}

const PROPERTIES: &[&str] = &[
    "energy",
    "resource",
    "polarizability",
    "gradient",
    "optimize",
    "frequencies",
];

fn validate_request(spec: &JobSpec) -> Result<()> {
    if crate::resource_thc::allocation::requested(spec).is_some_and(|s| s.rank_window.is_some()) {
        return Err(invalid(
            "THC allocation rank families cannot replace a retained SCF provider; use width-only allocation",
        ));
    }
    super::nuclear_energy::validate_optimization(spec)?;
    super::nuclear_energy::validate_frequencies(spec)?;
    let response = spec.task.prop.eq_ignore_ascii_case("polarizability");
    if let Some(InteractionSpec::Automatic { family }) = &spec.engine.interaction {
        // Bound the incoming family before the allowed-engine comparison below
        // clones request fields. Canonicalization must not clone an unbounded list.
        super::family_config::resolve(family)?;
        if !spec.task.prop.eq_ignore_ascii_case("resource") {
            return Err(invalid(
                "automatic interaction comparison requires a resource task",
            ));
        }
    }
    if spec.method.method.len() > 16
        || spec.task.prop.len() > 32
        || spec.schema != qemicore_common::schema::version::JOB_SCHEMA
        || !PROPERTIES.contains(&spec.task.prop.to_ascii_lowercase().as_str())
        || !["HF", "RHF", "UHF", "ROHF", "MP2"]
            .contains(&spec.method.method.to_ascii_uppercase().as_str())
        || spec.mol.geom.len() > 1_048_576
        || spec.method.basis.len() > 256
        || spec.mol.geom.lines().take(4097).count() > 4096
        || spec.mol.geom.split_whitespace().take(65_537).count() > 65_536
        || spec.mol.format.as_ref().is_some_and(|s| s.len() > 32)
        || [&spec.task.intent, &spec.task.experiment]
            .into_iter()
            .any(|s| s.as_ref().is_some_and(|s| s.len() > 4096))
    {
        return Err(invalid(
            "bounded current-schema HF/MP2 energy/resource/numerical-gradient/Cartesian-optimization/numerical-frequency or analytic HF polarizability request required",
        ));
    }
    if response
        && (spec.engine.response.as_deref() != Some("analytic")
            || spec.method.method.eq_ignore_ascii_case("MP2")
            || spec.task.resp_ensemble.is_some())
    {
        return Err(invalid(
            "retained polarizability requires explicit analytic HF/RHF/UHF/ROHF response; correlated response and combined RESP ensembles require separate integration",
        ));
    }
    if spec.task.prop.eq_ignore_ascii_case("gradient") && spec.task.resp_ensemble.is_some() {
        return Err(invalid(
            "combined retained nuclear gradients and RESP ensembles require separate integration",
        ));
    }
    validate_active(spec)?;
    validate_encoding(spec)?;
    validate_spectral(spec)?;
    validate_sparsity(spec)?;
    super::properties::charges::validate_request(&spec.task)?;
    // Bound the caller's list and strings before allowed-task/surrogate clones.
    // 128 AO-indexed fields plus density, ESP, HOMO and LUMO is the full domain.
    if spec.task.cubes.len() > 132 || spec.task.cubes.iter().any(|name| name.len() > 32) {
        return Err(invalid(
            "retained cubes require at most 132 field names of at most 32 bytes",
        ));
    }
    if spec.task.localize.as_ref().is_some_and(|s| s.len() > 32) {
        return Err(invalid("localization scheme exceeds 32 bytes"));
    }
    let allowed_method = energy_method(spec);
    let allowed_task = resource_task(spec);
    let e = &spec.engine;
    validate_engine_names(e)?;
    if spec.method != allowed_method
        || spec.task != allowed_task
        || *e != allowed_engine(spec)
        || spec.cell.is_some()
        || spec.product.is_some()
        || !spec.params.is_empty()
        || spec.rng_seed != 0
        || e.guess
            .as_ref()
            .is_some_and(|s| !s.eq_ignore_ascii_case("core"))
    {
        return Err(invalid(
            "shared-interaction jobs accept core-guess HF/MP2 energy/numerical-gradient/Cartesian-optimization/numerical-frequency or full/active resource controls, analytic HF polarizability, native ESP/RESP fits, Becke/Bader/Hirshfeld/Hirshfeld-I/CM5 partitions, closed-shell localization and bounded cube/Molden exports; other properties, targets, DFT and auxiliary fits require separate same-interaction support",
        ));
    }
    Ok(())
}

/// Called only after request-owned lists and engine names have been bounded.
fn allowed_engine(spec: &JobSpec) -> EngineSpec {
    let e = &spec.engine;
    let response = spec.task.prop.eq_ignore_ascii_case("polarizability");
    let frequencies = spec.task.prop.eq_ignore_ascii_case("frequencies");
    EngineSpec {
        interaction: e.interaction.clone(),
        rohf_convention: e.rohf_convention.clone(),
        convergence: e.convergence,
        max_iterations: e.max_iterations,
        linear_dependency_threshold: e.linear_dependency_threshold,
        diis_space: e.diis_space,
        guess: e.guess.clone(),
        level_shift: e.level_shift,
        second_order: e.second_order.clone(),
        stability: e.stability.clone(),
        response: if response { e.response.clone() } else { None },
        thermo: if frequencies { e.thermo.clone() } else { None },
        hessian_step: if frequencies { e.hessian_step } else { None },
        hessian_response: if frequencies {
            e.hessian_response.clone()
        } else {
            None
        },
        opt: if spec.task.prop.eq_ignore_ascii_case("optimize") {
            e.opt.clone()
        } else {
            None
        },
        ..EngineSpec::default()
    }
}

fn resource_task(spec: &JobSpec) -> TaskSpec {
    let resources = spec.task.prop.eq_ignore_ascii_case("resource");
    TaskSpec {
        prop: spec.task.prop.clone(),
        step: if spec.task.prop.eq_ignore_ascii_case("gradient")
            || spec.task.prop.eq_ignore_ascii_case("optimize")
            || spec.task.prop.eq_ignore_ascii_case("frequencies")
        {
            spec.task.step
        } else {
            None
        },
        charges: spec.task.charges.clone(),
        resp: spec.task.resp.clone(),
        resp_topology: spec.task.resp_topology.clone(),
        resp_import: spec.task.resp_import.clone(),
        resp_ensemble: spec.task.resp_ensemble.clone(),
        charge_grid: spec.task.charge_grid.clone(),
        hirshfeld_i: spec.task.hirshfeld_i,
        bader: spec.task.bader,
        bader_convergence: spec.task.bader_convergence,
        localize: spec.task.localize.clone(),
        cubes: spec.task.cubes.clone(),
        molden: spec.task.molden,
        precision: resources.then_some(spec.task.precision).flatten(),
        spectral: resources.then_some(spec.task.spectral).flatten(),
        sparsity: if resources {
            spec.task.sparsity.clone()
        } else {
            None
        },
        active_space: if resources {
            spec.task.active_space.clone()
        } else {
            None
        },
        encoding: if resources {
            spec.task.encoding.as_ref().map(|e| EncodingSpec {
                joint_allocation: e.joint_allocation,
                thc_allocation: e.thc_allocation,
                coefficient_bits: e.coefficient_bits,
                rotation_bits: e.rotation_bits,
                sf_allocation: e.sf_allocation,
                df_allocation: e.df_allocation.clone(),
                df_rotation_precision: e.df_rotation_precision,
                thc_rotation_precision: e.thc_rotation_precision,
                thc_preparation_bits: e.thc_preparation_bits,
                uniform_preparation: e.uniform_preparation,
                parallel_factory: e.parallel_factory,
                logical_counts: e.logical_counts,
                factory_optimization: e.factory_optimization,
                heterogeneous_optimization: e.heterogeneous_optimization,
                ..EncodingSpec::default()
            })
        } else {
            None
        },
        intent: spec.task.intent.clone(),
        experiment: spec.task.experiment.clone(),
        ..TaskSpec::default()
    }
}

fn validate_engine_names(e: &EngineSpec) -> Result<()> {
    if [&e.guess, &e.rohf_convention, &e.response]
        .into_iter()
        .any(|s| s.as_ref().is_some_and(|s| s.len() > 16))
        || e.second_order
            .as_ref()
            .and_then(|s| s.mode.as_ref())
            .is_some_and(|s| s.len() > 16)
        || e.stability
            .as_ref()
            .and_then(|s| s.mode.as_ref())
            .is_some_and(|s| s.len() > 16)
        || matches!(&e.interaction, Some(InteractionSpec::Thc { objective: Some(s), .. }) if s.len() > 16)
    {
        return Err(invalid(
            "solver and provider control names require at most 16 bytes",
        ));
    }
    Ok(())
}

fn validate_sparsity(spec: &JobSpec) -> Result<()> {
    if let Some(request) = &spec.task.sparsity {
        // Bound caller-owned lists before either allowed-task or surrogate clones.
        if request
            .thresholds_ha
            .as_ref()
            .is_some_and(|t| t.len() > qemicore_resource::sparsity::MAX_THRESHOLDS)
        {
            return Err(invalid("at most 64 sparsity thresholds supported"));
        }
    }
    Ok(())
}

fn validate_spectral(spec: &JobSpec) -> Result<()> {
    if spec.task.spectral.is_some()
        && (spec.mol.mult != 1
            || !["HF", "RHF", "MP2"]
                .iter()
                .any(|m| spec.method.method.eq_ignore_ascii_case(m)))
    {
        return Err(invalid(
            "spectral diagnostics require a restricted closed-shell HF/MP2 resource reference",
        ));
    }
    Ok(())
}

fn energy_method(spec: &JobSpec) -> MethodSpec {
    MethodSpec {
        method: spec.method.method.clone(),
        basis: spec.method.basis.clone(),
        frozen_core: spec.method.frozen_core.clone(),
        fno_threshold: spec.method.fno_threshold,
        ..MethodSpec::default()
    }
}

fn validate_encoding(spec: &JobSpec) -> Result<()> {
    if spec.task.encoding.as_ref().is_some_and(|e| {
        e.df_allocation
            .as_ref()
            .is_some_and(|a| a.thresholds_ha.len() > 128)
    }) {
        return Err(invalid("at most 128 DF allocation thresholds supported"));
    }
    Ok(())
}

fn validate_active(spec: &JobSpec) -> Result<()> {
    let Some(active) = &spec.task.active_space else {
        return Ok(());
    };
    if active.orbitals == 1 {
        return Err(invalid(
            "resource circuits require at least two selected spatial orbitals",
        ));
    }
    if !spec.task.prop.eq_ignore_ascii_case("resource")
        || spec.mol.mult != 1
        || !["HF", "RHF", "MP2"].contains(&spec.method.method.to_ascii_uppercase().as_str())
        || active.selection.as_ref().is_some_and(|s| s.len() > 16)
        || active
            .atomic_orbitals
            .as_ref()
            .is_some_and(|a| a.len() > 128 || a.iter().any(|s| s.len() > 64))
    {
        return Err(invalid(
            "bounded active-space controls require a closed-shell HF/RHF/MP2 resource reference",
        ));
    }
    Ok(())
}

pub(super) fn validate_active_dimensions(
    resolved: &crate::settings::Resolved,
    occupied: usize,
    functions: usize,
) -> Result<()> {
    let Some(active) = resolved
        .active_space
        .as_ref()
        .filter(|a| matches!(a.selection, "window" | "natural"))
    else {
        return Ok(());
    };
    // Bound counts before subtraction/addition, allocation, or any cache lookup.
    // Overlap pruning may still reduce the dimension after SCF; selection checks
    // the actual retained frame again rather than assuming this AO upper bound.
    if occupied > functions
        || active.orbitals < 2
        || active.orbitals > functions
        || !active.electrons.is_multiple_of(2)
        || active.electrons > 2 * occupied
    {
        return Err(invalid(
            "active counts must fit the closed-shell reference and AO dimension",
        ));
    }
    qemicore_corr::active::window(occupied, functions, active.electrons, active.orbitals)?;
    Ok(())
}

pub(super) fn settings(resolved: &crate::settings::Resolved, provider_bytes: u64) -> fb::Settings {
    let s = resolved.scf;
    fb::Settings {
        convergence: s.convergence,
        max_iterations: s.max_iterations,
        linear_dependency_threshold: s.linear_dependency_threshold,
        diis_space: s.diis_space,
        level_shift: Energy::hartree(s.level_shift),
        second_order: s.second_order,
        stability: s.stability,
        provider_workspace_bytes: provider_bytes,
    }
}

pub(super) fn workspace(
    n: usize,
    spec: &InteractionSpec,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
) -> Result<u64> {
    if let InteractionSpec::Automatic { family } = spec {
        return super::automatic::workspace(
            n,
            family,
            resolved,
            mol,
            hirshfeld_bytes,
            moment_bytes,
        );
    }
    let extra = super::ensemble::workspace(
        n,
        super::ensemble::Mode::Explicit(spec),
        &resolved.spec,
        mol,
        moment_bytes,
    )?;
    let native = fixed_workspace(n, spec, resolved, mol, extra, hirshfeld_bytes, moment_bytes)?;
    if resolved.spec.task.resp_ensemble.is_some() {
        super::ensemble::total_bytes(native)
    } else {
        Ok(native)
    }
}

pub(super) fn provider_workspace(functions: usize, spec: &InteractionSpec) -> Result<u64> {
    let pairs = functions
        .checked_mul(functions)
        .ok_or_else(|| invalid("workspace size overflow"))?;
    let pair = u64::try_from(pairs).map_err(|_| invalid("workspace size overflow"))?;
    let fit = match spec {
        InteractionSpec::Automatic { .. } => unreachable!("handled above"),
        InteractionSpec::Spectral { .. } => 0,
        InteractionSpec::Thc { rank, .. } => {
            if let Some(controls) = rank_controls(spec, functions)? {
                super::selection::workspace_bytes(functions, pairs, controls)?
                    .checked_add(super::selection_report::workspace_bytes(functions, *rank)?)
                    .ok_or_else(|| invalid("rank-selection workspace overflow"))?
            } else {
                thc::fit_workspace_bytes(functions, *rank, pairs, fit_settings(spec)?)?
            }
        }
    };
    fit.checked_add(
        pair.checked_mul(64)
            .and_then(|v| v.checked_add(8 << 20))
            .ok_or_else(|| invalid("provider workspace overflow"))?,
    )
    .ok_or_else(|| invalid("provider workspace overflow"))
}

pub(super) fn fixed_workspace(
    n: usize,
    spec: &InteractionSpec,
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    conformer_bytes: u64,
    hirshfeld_bytes: u64,
    moment_bytes: u64,
) -> Result<u64> {
    let functions = n;
    let n = u64::try_from(n).map_err(|_| invalid("workspace size overflow"))?;
    let pair = n
        .checked_mul(n)
        .ok_or_else(|| invalid("workspace size overflow"))?;
    let fourth = pair
        .checked_mul(pair)
        .ok_or_else(|| invalid("workspace size overflow"))?;
    // Full possible direct-factor capacity (including Vec growth), duplicate
    // input factors, hashing, retained providers, orbital frames and all three
    // OV blocks/FNO work coexist. This is conservative shape admission, not
    // a prediction of compressed rank or process RSS. Fit workspace is also an
    // upper allowance for the smaller THC callback scratch at the same rank.
    let provider = provider_workspace(functions, spec)?;
    let scf = fb::workspace_bytes(functions, settings(resolved, provider))?;
    let properties = super::properties::workspace(
        functions,
        &resolved.spec.task,
        mol,
        conformer_bytes,
        hirshfeld_bytes,
        moment_bytes,
    )?;
    let resource = if resolved.spec.task.prop == "resource" {
        super::resource::workspace(functions, spec, resolved, mol)?
    } else {
        0
    };
    fourth
        .checked_mul(256)
        .and_then(|v| v.checked_add(4096 * pair))
        .and_then(|v| provider.checked_mul(8).and_then(|p| v.checked_add(p)))
        .and_then(|v| v.checked_add(scf))
        .and_then(|v| v.checked_add(properties))
        .and_then(|v| v.checked_add(resource))
        .and_then(|v| v.checked_add(PARSER_BYTES))
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("workspace size overflow"))
}
