//! Native opt-in spectral diagnostics over the actual resource Hamiltonian.
use qemicore_common::schema::{
    job::{JobSpec, SpectralSpec},
    result::{CalcResult, ResourceInfo},
    spectral::{SpectralInfo, SpectralStop},
};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_resource::{
    encoding::DoubleFactorized,
    hamiltonian::{
        SpectralHamiltonian,
        sector::{self, SectorSolverOptions, SectorStop},
    },
};
use qemicore_tensor::dense::Matrix;
mod block;

pub(crate) const METHOD: &str = "native-fixed-h-spectral-ritz/1";
const MODEL: &str = "Native restarted lowest-Ritz diagnostic at fixed normal-ordered h, over the actual full/active resource factors spectrally truncated at engine.cholesky_threshold. Nuclear and already-folded core constants are added once after electronic iteration. Closed-shell active alpha/beta counts are derived from the resource reference. The deterministic nonuniform full-support start can miss a lower invariant eigenspace: a converged residual is not a global ground-state or floating-point certificate. This is not the fixed-T-prime SF/DF encoded operator, the SCF energy, or a contribution to the prospective quantum-energy budget. Basis, prior factorization, active-space, spectral-truncation and physical errors are not certified by this residual. Wavefunctions remain available only through the native Rust API; no external runtime is used.";
const RETAINED_MODEL: &str = "Native single/block lowest-Ritz diagnostic at fixed folded normal-ordered h over the actual retained full/active reference factors, with zero additional requested spectral threshold. Source Cholesky/provider thresholds are not reapplied; SF/DF allocation replacements are not used and THC is not refitted. Actual selected alpha/beta counts exclude folded cores; nuclear and electronic core constants are restored once. Deterministic starts and converged residuals do not certify globally lowest states, spin assignments, physical accuracy or outward-rounded arithmetic. Diagnostic energies do not replace SCF energies, encoded operators or quantum-energy budgets. Wavefunctions stay in the native Rust API; no external runtime is used.";

pub(crate) fn retained_reference(info: &mut SpectralInfo) {
    info.model = RETAINED_MODEL.into();
}

fn diagnostic_model(roots: usize, retained: bool) -> &'static str {
    if retained {
        RETAINED_MODEL
    } else if roots > 1 {
        block::MODEL
    } else {
        MODEL
    }
}

pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = SectorSolverOptions::default();
    serde_json::json!({
        "path": "task.spectral", "default": null,
        "requires": "pinned closed-shell resource reference with Cholesky factors",
        "diagnostics": "resource.spectral", "method": METHOD,
        "max_orbitals": sector::MAX_SECTOR_ORBITALS,
        "max_determinants": sector::MAX_SECTOR_DETERMINANTS,
        "residual_tolerance_ha": defaults.residual_tolerance_ha,
        "max_iterations": defaults.max_iterations,
        "max_subspace": defaults.max_subspace,
        "max_roots": sector::block::MAX_ROOTS,
        "multi_root_method": block::METHOD,
        "global_ground_state_certified": false,
        "convention": "fixed normal-ordered h, actual retained full/active spectral factors; separate from SCF and fixed-T-prime encoded energies"
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.spectral".into(),
        message: message.into(),
    }
}

fn options(request: SpectralSpec) -> Result<SectorSolverOptions> {
    let defaults = SectorSolverOptions::default();
    SectorSolverOptions {
        residual_tolerance_ha: request
            .residual_tolerance_ha
            .unwrap_or(defaults.residual_tolerance_ha),
        max_iterations: request.max_iterations.unwrap_or(defaults.max_iterations),
        max_subspace: request.max_subspace.unwrap_or(defaults.max_subspace),
    }
    .validate()
    .map_err(|e| invalid(&e.to_string()))
}

fn materialize(options: SectorSolverOptions, roots: usize) -> SpectralSpec {
    SpectralSpec {
        roots: (roots > 1).then_some(roots),
        residual_tolerance_ha: Some(options.residual_tolerance_ha),
        max_iterations: Some(options.max_iterations),
        max_subspace: Some(options.max_subspace),
    }
}

pub(crate) fn canonical(spec: &JobSpec) -> Result<Option<SpectralSpec>> {
    let Some(request) = spec.task.spectral else {
        return Ok(None);
    };
    let retained = spec.engine.interaction.is_some();
    if spec.task.prop != "resource"
        || (!retained && spec.engine.cholesky_threshold.is_none())
        || (retained
            && !["HF", "RHF", "MP2"]
                .iter()
                .any(|m| spec.method.method.eq_ignore_ascii_case(m)))
        || spec.mol.mult != 1
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
    {
        return Err(invalid(
            "requires a pinned closed-shell resource job with engine.cholesky_threshold or a restricted retained interaction; target/budget contracts have no spectral timing or accuracy model",
        ));
    }
    let roots = request.roots.unwrap_or(1);
    if !(1..=sector::block::MAX_ROOTS).contains(&roots) {
        return Err(invalid(
            "roots must be one through 64, subject to the sector dimension",
        ));
    }
    Ok(Some(materialize(options(request)?, roots)))
}

pub(crate) fn workspace_bytes(
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    n: usize,
) -> Result<u64> {
    let Some(request) = resolved.spec.task.spectral else {
        return Ok(0);
    };
    let settings = options(request)?;
    let roots = request.roots.unwrap_or(1);
    let plan = match resolved.active_space.as_ref() {
        Some(active) if active.orbitals == 0 && roots > 1 => {
            sector::block::maximum_work_plan(settings, roots)?
        }
        Some(active) if active.orbitals == 0 => sector::maximum_work_plan(settings)?,
        Some(active) => closed_plan(active.orbitals, active.electrons, settings, roots)?,
        None => closed_plan(n, mol.n_electrons()? as usize, settings, roots)?,
    };
    // Allow eight n^4-sized f64 groups for simultaneously live AO/MO tensors,
    // Cholesky factors, reconstruction/transform scratch and spectral rotations,
    // plus exact sector storage/iteration admission. Dynamic
    // active selection budgets the maximum admitted native sector, not a guessed rank.
    let n = n as u64;
    n.checked_pow(4)
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| {
            n.checked_pow(2)
                .and_then(|n2| n2.checked_mul(256))
                .and_then(|matrix| v.checked_add(matrix))
        })
        .and_then(|v| v.checked_add(plan.bytes))
        .and_then(|v| v.checked_add(1024 * 1024))
        .ok_or_else(|| invalid("spectral workflow memory estimate overflow"))
}

fn closed_plan(
    n: usize,
    electrons: usize,
    settings: SectorSolverOptions,
    roots: usize,
) -> Result<sector::SectorWorkPlan> {
    if !electrons.is_multiple_of(2) {
        return Err(invalid(
            "the resource reference must have an even active-electron count",
        ));
    }
    if roots > 1 {
        sector::block::work_plan(n, electrons / 2, electrons / 2, settings, roots)
    } else {
        sector::work_plan(n, electrons / 2, electrons / 2, settings)
    }
}

pub(crate) fn estimate(
    ctx: &Ctx,
    vectors: &[Matrix<f64>],
    operators: (&Matrix<f64>, &Matrix<f64>, f64, f64),
    threshold: f64,
    electrons: usize,
    request: SpectralSpec,
) -> Result<SpectralInfo> {
    let (h, _, nuclear, core) = operators;
    let settings = options(request)?;
    let roots = request.roots.unwrap_or(1);
    let plan = closed_plan(h.rows(), electrons, settings, roots)?;
    ctx.memory().check(plan.bytes)?;
    let stage = ctx.stage("resource/spectral");
    let ctx = stage.ctx();
    // A discarded first factorization is a valid zero two-electron operator.
    let zero = vectors
        .is_empty()
        .then(|| vec![Matrix::zeros(h.rows(), h.rows())]);
    let factors =
        DoubleFactorized::from_vectors(ctx, zero.as_deref().unwrap_or(vectors), threshold)?;
    let hamiltonian = SpectralHamiltonian::new(ctx, h, &factors, nuclear, core)?;
    let sector = hamiltonian.sector(ctx, electrons / 2, electrons / 2)?;
    if roots > 1 {
        return block::estimate(
            ctx,
            &sector,
            &factors,
            (h.rows(), electrons, nuclear, core),
            threshold,
            settings,
            roots,
        );
    }
    let pair = sector.lowest_ritz(ctx, &settings, None)?;
    Ok(SpectralInfo {
        roots: None,
        method: METHOD.into(),
        settings: materialize(settings, roots),
        orbitals: h.rows(),
        alpha_electrons: electrons / 2,
        beta_electrons: electrons / 2,
        determinants: plan.determinants,
        factor_threshold: threshold,
        factor_rank: factors.summary().rank,
        factor_eigenvectors: factors.summary().eigenvectors,
        electronic_energy_ha: pair.electronic_energy,
        nuclear_repulsion_ha: nuclear,
        core_energy_ha: core,
        total_energy_ha: pair.energy,
        residual_norm_ha: pair.residual_norm_ha,
        iterations: pair.iterations,
        operator_applications: pair.operator_applications,
        restarts: pair.restarts,
        subspace_dimension: pair.subspace_dimension,
        full_sector_subspace: pair.full_sector_subspace,
        stop: match pair.stop {
            SectorStop::ResidualConverged => SpectralStop::ResidualConverged,
            SectorStop::IterationLimit => SpectralStop::IterationLimit,
            SectorStop::SubspaceExhausted => SpectralStop::SubspaceExhausted,
        },
        model: MODEL.into(),
    })
}

pub(crate) fn warn_unfinished(
    resource: Option<&ResourceInfo>,
    warnings: &mut Vec<qemicore_common::error::Warning>,
) {
    if let Some(info) = resource.and_then(|r| r.spectral.as_ref())
        && info.stop != SpectralStop::ResidualConverged
    {
        let residual = info.roots.as_ref().map_or(info.residual_norm_ha, |block| {
            block
                .states
                .iter()
                .map(|r| r.residual_norm_ha)
                .fold(0_f64, f64::max)
        });
        let subject = if info.roots.is_some() {
            "At least one retained Ritz energy"
        } else {
            "The retained Ritz energy"
        };
        warnings.push(qemicore_common::error::Warning {
            code: "SPECTRAL_RESIDUAL_NOT_REACHED".into(), severity: qemicore_common::error::Severity::Warning,
            stage: "resource/spectral".into(),
            message: format!("Spectral iteration stopped at {:?} with measured residual {:.6e} Ha. {subject} is unconverged; SCF energies and resource costs are unchanged. No global ground-state or physical-accuracy certification is claimed.", info.stop, residual),
        });
    }
}

pub(crate) fn is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    let Ok(request) = canonical(spec) else {
        return false;
    };
    let Some(request) = request else {
        return result
            .resource
            .as_ref()
            .is_none_or(|r| r.spectral.is_none());
    };
    let Some(resource) = result.resource.as_ref() else {
        return false;
    };
    let Some(info) = resource.spectral.as_ref() else {
        return false;
    };
    if !source_matches(spec, resource, info) || result.error.is_some() || !result.diag.converged {
        return false;
    }
    let Ok(settings) = options(request) else {
        return false;
    };
    let Ok(plan) = closed_plan(
        info.orbitals,
        info.alpha_electrons.saturating_add(info.beta_electrons),
        settings,
        request.roots.unwrap_or(1),
    ) else {
        return false;
    };
    let finite = [
        info.electronic_energy_ha,
        info.nuclear_repulsion_ha,
        info.core_energy_ha,
        info.total_energy_ha,
        info.residual_norm_ha,
    ]
    .iter()
    .all(|x| x.is_finite());
    let roots = request.roots.unwrap_or(1);
    (if roots > 1 {
        block::is_current(info, settings, roots, spec.engine.interaction.is_some())
    } else {
        single_is_current(info, settings, spec.engine.interaction.is_some())
    }) && info.settings == request
        && Some(info.factor_threshold)
            == if spec.engine.interaction.is_some() {
                Some(0.0)
            } else {
                spec.engine.cholesky_threshold
            }
        && info.orbitals == resource.orbitals
        && info.alpha_electrons == info.beta_electrons
        && resource.active_space.as_ref().is_none_or(|a| {
            a.electrons == 2 * info.alpha_electrons
                && a.core_energy.to_bits() == info.core_energy_ha.to_bits()
        })
        && info.determinants == plan.determinants
        && finite
        && info.residual_norm_ha >= 0.0
        && info.total_energy_ha.to_bits()
            == (info.electronic_energy_ha + (info.nuclear_repulsion_ha + info.core_energy_ha))
                .to_bits()
        && (1..=settings.max_iterations).contains(&info.iterations)
        && info.restarts < info.iterations
        && (1..=settings.max_subspace.min(info.determinants)).contains(&info.subspace_dimension)
        && info.full_sector_subspace == (info.subspace_dimension == info.determinants)
        && (info.stop != SpectralStop::IterationLimit || info.iterations == settings.max_iterations)
        && info.factor_eigenvectors >= info.factor_rank
        && info
            .factor_rank
            .checked_mul(info.orbitals)
            .is_some_and(|max| info.factor_eigenvectors <= max)
        && (info.stop == SpectralStop::ResidualConverged
            || result
                .warnings
                .iter()
                .any(|w| w.code == "SPECTRAL_RESIDUAL_NOT_REACHED"))
}

fn single_is_current(info: &SpectralInfo, settings: SectorSolverOptions, retained: bool) -> bool {
    info.roots.is_none()
        && info.method == METHOD
        && info.model == diagnostic_model(1, retained)
        && info.operator_applications == 2 * info.iterations
        && (info.stop == SpectralStop::ResidualConverged)
            == (info.residual_norm_ha <= settings.residual_tolerance_ha)
}

fn source_matches(spec: &JobSpec, resource: &ResourceInfo, info: &SpectralInfo) -> bool {
    use qemicore_mol::io;
    let parsed = (|| {
        let format = spec.mol.format.as_deref().map_or_else(
            || io::Format::classify(&spec.mol.geom),
            io::Format::from_name,
        )?;
        let mol = io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)?;
        Ok::<_, QError>((mol.n_electrons()? as usize, mol.nuclear_repulsion()?))
    })();
    let Ok((total, nuclear)) = parsed else {
        return false;
    };
    if nuclear.to_bits() != info.nuclear_repulsion_ha.to_bits() {
        return false;
    }
    let expected = resource
        .active_space
        .as_ref()
        .map_or(total, |a| a.electrons);
    if expected != info.alpha_electrons.saturating_add(info.beta_electrons) {
        return false;
    }
    match resource.active_space.as_ref() {
        Some(active) => {
            active
                .core_orbitals
                .checked_mul(2)
                .and_then(|core| core.checked_add(active.electrons))
                == Some(total)
                && active.orbitals == info.orbitals
        }
        None => info.core_energy_ha.to_bits() == 0.0_f64.to_bits(),
    }
}
