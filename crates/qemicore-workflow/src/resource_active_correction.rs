//! Actual selected-frame correction, separate from classical and encoded energies.
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        active_correction::{ActiveCorrectionInfo, ActiveCorrectionInput, METHOD, MODEL},
        error_term::ErrorTerm,
        job::JobSpec,
        result::ActiveSpaceInfo,
    },
};
use qemicore_corr::{
    active::{ActiveHamiltonian, ActiveSpace},
    ao2mo,
    casci::Sector,
    mrpt::{self, nevpt2},
};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub(crate) const FACTOR_STORAGE_MODEL: &str = " with streamed encoding integrals; the native diagnostic reconstructs the full selected-frame MO n^4 tensor";
pub(crate) const FACTOR_BUDGET_MODEL: &str = "The active-space budget uses the absolute native fixed-orbital SC-NEVPT2 correction in the actual selected full frame, including reference-inactive excitations. The legacy canonical-window outside-MP2 value is reported separately and is not added to this budget; the correction is an uncalibrated heuristic, not a rigorous truncation bound.";

/// Largest selected frame the diagnostic takes, in spatial orbitals. Workflow
/// policy for a diagnostic that holds the frame's `n^4` integrals, and the
/// width of the report's validation; the general NEVPT2 it runs
/// (`qemicore_corr::mrpt::nevpt2`, strongly contracted, factored evaluation)
/// has no such ceiling of its own.
pub(crate) const MAX_FULL_ORBITALS: usize = 32;

/// The diagnostic's settings: the strongly contracted energy alone, by the
/// factored evaluation, no frozen core.
fn settings() -> nevpt2::Settings {
    nevpt2::Settings::default()
}

/// Bytes of the frame's reconstructed `n^4` integrals and one-body matrix,
/// rounded up to a mebibyte: held by this module beside the native workspace.
fn frame_bytes(n: usize) -> Result<u64> {
    let n = u64::try_from(n).map_err(|_| invalid("workspace overflow"))?;
    n.checked_pow(4)
        .and_then(|v| v.checked_add(n * n))
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| v.checked_add(4096))
        .map(|v| v.div_ceil(1 << 20) * (1 << 20))
        .ok_or_else(|| invalid("workspace overflow"))
}

/// Worker threads the planned admission counts the native per-worker buffers
/// for. The native figure grows with the pool it is asked in; a plan is
/// recorded in results that must be the same bytes on any worker count, so it
/// is priced at this fixed count, which covers every run on at most as many
/// threads (the run's own admission still checks the pool it runs in).
pub(crate) const PLANNED_WORKERS: usize = 256;

/// Planned admission of the diagnostic on orbital-pair factors: the native
/// workspace at [`PLANNED_WORKERS`] and the reconstructed frame. Independent
/// of the pool it is called in.
pub(crate) fn factor_workspace_bytes(n: usize, space: &ActiveSpace, sector: Sector) -> Result<u64> {
    if n > MAX_FULL_ORBITALS {
        return Err(too_wide(n));
    }
    nevpt2::workspace_bytes_for_workers(n, space, sector, &settings(), PLANNED_WORKERS)?
        .checked_add(frame_bytes(n)?)
        .ok_or_else(|| invalid("workspace overflow"))
}

fn too_wide(n: usize) -> QError {
    invalid(&format!(
        "the selected frame has {n} orbitals; the correlated diagnostic takes at most {MAX_FULL_ORBITALS}"
    ))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "task.active_space.diagnostic".into(),
        message: message.into(),
    }
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "path": "task.active_space.diagnostic", "default": "mp2", "options": ["mp2", "nevpt2"],
        "requires": "pinned restricted HF/RHF/MP2 without functional, paired ECP-RHF/RKS or native X2C-RHF/RKS; resource job without target/budget contract",
        "report": "resource.active_space.correction", "confidence": "Heuristic",
        "library": "qemicore_corr::mrpt::nevpt2 (strongly contracted, factored evaluation)",
        "max_full_orbitals": MAX_FULL_ORBITALS,
        "max_cas_determinants": qemicore_corr::casci::MAX_DETERMINANTS,
        "cas_determinants_scope": "the reference sector and every active sector with up to two electrons added or removed",
        "planned_workers": PLANNED_WORKERS,
        "requires_cholesky": false,
        "dense_reconstruction": true, "external_runtime": false,
        "verification_in_progress": false
    })
}

pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task
        .active_space
        .as_ref()
        .and_then(|a| a.diagnostic.as_deref())
        .is_some_and(|s| s.eq_ignore_ascii_case("nevpt2"))
}

pub(crate) fn resolve(spec: &JobSpec) -> Result<bool> {
    crate::resource_active_bound::resolve(spec)?;
    match spec
        .task
        .active_space
        .as_ref()
        .and_then(|a| a.diagnostic.as_deref())
    {
        None => return Ok(false),
        Some(s) if s.eq_ignore_ascii_case("mp2") => return Ok(false),
        Some(s) if s.eq_ignore_ascii_case("enclosed") => {
            return Ok(false);
        }
        Some(s) if s.eq_ignore_ascii_case("nevpt2") => {}
        Some(_) => return Err(invalid("expected mp2, nevpt2 or enclosed")),
    }
    let paired = ["ECP-RHF", "ECP-RKS"]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m));
    let x2c = ["X2C-RHF", "X2C-RKS"]
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m));
    if spec.task.prop != "resource"
        || spec.mol.mult != 1
        || !(paired
            || x2c
            || ["HF", "RHF", "MP2"]
                .iter()
                .any(|m| spec.method.method.eq_ignore_ascii_case(m)))
        || (!paired && !x2c && (!spec.method.functional.is_empty() || spec.method.xc.is_some()))
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
    {
        return Err(invalid(
            "nevpt2 requires a pinned closed-shell HF/RHF/MP2 without functional, paired ECP-RHF/RKS or native X2C-RHF/RKS resource job without target/budget contracts; no calibrated timing or accuracy model is available",
        ));
    }
    Ok(true)
}

fn sector(space: &ActiveSpace) -> Result<Sector> {
    if !space.electrons.is_multiple_of(2) {
        return Err(invalid(
            "restricted correction requires even active electrons",
        ));
    }
    Ok(Sector {
        alpha: space.electrons / 2,
        beta: space.electrons / 2,
    })
}

// The maximum over every admissible post-SCF rank/partition, not an assumed
// full-rank AO metric or guessed AVAS/entropy output. Native caps still apply
// to the actual selected frame before any n^4 reconstruction.
pub(crate) fn workspace_bytes(
    resolved: &crate::settings::Resolved,
    mol: &qemicore_mol::Molecule,
    nbf: usize,
) -> Result<u64> {
    let Some(settings) = resolved.active_space.as_ref().filter(|s| s.correlated) else {
        return Ok(0);
    };
    let occupied = mol.occupation()?.alpha;
    let mut maximum = None;
    for n in occupied..=nbf.min(MAX_FULL_ORBITALS) {
        for core in 0..=occupied {
            for m in (occupied - core)..=(n - core) {
                let electrons = 2 * (occupied - core);
                if settings.orbitals != 0
                    && (settings.orbitals != m || settings.electrons != electrons)
                {
                    continue;
                }
                let space = ActiveSpace {
                    core: (0..core).collect(),
                    active: (core..core + m).collect(),
                    electrons,
                };
                if let Ok(bytes) = factor_workspace_bytes(n, &space, sector(&space)?) {
                    maximum = Some(maximum.unwrap_or(0).max(bytes));
                }
            }
        }
    }
    let native = maximum.ok_or_else(|| {
        invalid("no admissible native correction partition within the orbital/determinant limits")
    })?;
    // Eight AO-sized fourth-power arrays cover caller-owned integrals/factors,
    // full rectangular transform intermediates and retained MO storage. Matrix
    // and report storage are additional. This deliberately also covers direct
    // and retained providers; a small nmo alone cannot bound AO transform scratch.
    let n = u64::try_from(nbf).map_err(|_| invalid("workspace overflow"))?;
    n.checked_pow(4)
        .and_then(|v| v.checked_mul(64))
        .and_then(|v| {
            n.checked_pow(2)
                .and_then(|n2| n2.checked_mul(256))
                .and_then(|a| v.checked_add(a))
        })
        .and_then(|v| v.checked_add(native))
        .and_then(|v| v.checked_add(1 << 20))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("workspace overflow"))
}

fn summary(
    correction: &nevpt2::Nevpt2Result,
    space: &ActiveSpace,
    input: ActiveCorrectionInput,
) -> Result<ActiveCorrectionInfo> {
    let spin = sector(space)?;
    let info = ActiveCorrectionInfo {
        method: METHOD.into(),
        model: MODEL.into(),
        input,
        full_orbitals: correction.rotation.rows(),
        core: space.core.clone(),
        active: space.active.clone(),
        alpha_electrons: spin.alpha,
        beta_electrons: spin.beta,
        reference_energy_ha: correction.reference_energy,
        correction_energy_ha: correction.strongly_contracted.correction,
        total_energy_ha: correction.strongly_contracted.total,
        reference_residual_norm_ha: correction.reference_residual_norm,
        perturber_count: correction.perturbers,
        minimum_gap_ha: correction.strongly_contracted.smallest_denominator,
    };
    info.validate()?;
    Ok(info)
}

pub(crate) fn dense(
    ctx: &Ctx,
    h_ao: &Matrix<f64>,
    eri: &[f64],
    coefficients: &Matrix<f64>,
    space: &ActiveSpace,
) -> Result<ActiveCorrectionInfo> {
    ctx.check_cancelled()?;
    let n = coefficients.cols();
    let spin = sector(space)?;
    if n > MAX_FULL_ORBITALS {
        return Err(too_wide(n));
    }
    let native = nevpt2::workspace_bytes(n, space, spin, &settings())?;
    if n > coefficients.rows() {
        return Err(invalid("selected frame has more MOs than AOs"));
    }
    let retained = frame_bytes(n)?;
    let a = coefficients.rows() as u64;
    let transform = a
        .checked_pow(4)
        .and_then(|v| v.checked_mul(32))
        .and_then(|v| {
            a.checked_pow(2)
                .and_then(|a2| a2.checked_mul(64))
                .and_then(|x| v.checked_add(x))
        })
        .ok_or_else(|| invalid("transform workspace overflow"))?;
    ctx.memory().check(
        retained
            .checked_add(native.max(transform))
            .ok_or_else(|| invalid("workspace overflow"))?,
    )?;
    let _retained = Reservation::new(ctx, retained)?;
    let full = ActiveHamiltonian {
        one_body: ao2mo::one_electron(h_ao, coefficients)?,
        two_body: ao2mo::full(ctx, eri, coefficients)?,
        core_energy: 0.0,
    };
    let reference = mrpt::Reference {
        hamiltonian: &full,
        space,
        sector: spin,
    };
    summary(
        &nevpt2::run(ctx, &reference, &settings())?,
        space,
        ActiveCorrectionInput::Dense,
    )
}

pub(crate) fn factors(
    ctx: &Ctx,
    one: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    space: &ActiveSpace,
) -> Result<ActiveCorrectionInfo> {
    ctx.check_cancelled()?;
    let n = one.rows();
    let spin = sector(space)?;
    if n > MAX_FULL_ORBITALS {
        return Err(too_wide(n));
    }
    // What this run needs in the pool it runs in: the native workspace and
    // the frame rebuilt beside it.
    ctx.memory().check(
        nevpt2::workspace_bytes(n, space, spin, &settings())?
            .checked_add(frame_bytes(n)?)
            .ok_or_else(|| invalid("workspace overflow"))?,
    )?;
    // The rebuilt frame is this module's; the native run reserves its own.
    // The helper checks the array against what is free and does not reserve
    // it, so the reservation follows it: reserving first would count the
    // frame twice in that check.
    let full = mrpt::hamiltonian_from_pair_factors(ctx, one, vectors, 0.0)?;
    let _retained = Reservation::new(ctx, frame_bytes(n)?)?;
    let reference = mrpt::Reference {
        hamiltonian: &full,
        space,
        sector: spin,
    };
    summary(
        &nevpt2::run(ctx, &reference, &settings())?,
        space,
        ActiveCorrectionInput::OrbitalPairFactors {
            count: vectors.len(),
        },
    )
}

pub(crate) fn term(info: &ActiveSpaceInfo) -> Result<ErrorTerm> {
    if let Some(bound) = &info.bound {
        return crate::resource_active_bound::term(bound);
    }
    match &info.correction {
        Some(correction) => qemicore_resource::budget::correlated_active_space(correction),
        // An absent diagnostic is not a zero one: there is no term to build,
        // and the route that recorded the omission names it in the budget.
        None => Ok(qemicore_resource::budget::active_space(
            info.correlation_outside.ok_or_else(|| {
                invalid("no outside-MP2 diagnostic was computed for this active space")
            })?,
            info.electrons,
            info.orbitals,
        )),
    }
}

// Declaration freshness, not scientific authentication. Retained providers
// additionally bind the explicit partition and replay their actual calculation.
pub(crate) fn current(info: &ActiveSpaceInfo, spec: &JobSpec) -> bool {
    if crate::resource_active_bound::requested(spec) != info.bound.is_some() {
        return false;
    }
    if requested(spec) != info.correction.is_some() {
        return false;
    }
    let Some(c) = &info.correction else {
        return true;
    };
    if c.validate().is_err()
        || c.core.len() != info.core_orbitals
        || c.active.len() != info.orbitals
        || c.alpha_electrons != c.beta_electrons
        || c.alpha_electrons + c.beta_electrons != info.electrons
    {
        return false;
    }
    let Ok(mol) = crate::settings::molecule_of(spec) else {
        return false;
    };
    if mol.n_electrons().ok().map(|n| n as usize) != Some(2 * c.core.len() + info.electrons) {
        return false;
    }
    let Ok(basis) =
        qemicore_basis::BasisSet::build(&crate::settings::largest_rung(&spec.method.basis), &mol)
    else {
        return false;
    };
    // Pruning may reduce the actual rank. The declared rank may not exceed
    // the actual AO basis; exact retained rank additionally binds to its frame.
    if c.full_orbitals > basis.n_functions() {
        return false;
    }
    let space = ActiveSpace {
        core: c.core.clone(),
        active: c.active.clone(),
        electrons: info.electrons,
    };
    if c.full_orbitals > MAX_FULL_ORBITALS
        || nevpt2::workspace_bytes(
            c.full_orbitals,
            &space,
            Sector {
                alpha: c.alpha_electrons,
                beta: c.beta_electrons,
            },
            &settings(),
        )
        .is_err()
    {
        return false;
    }
    let Some(request) = &spec.task.active_space else {
        return false;
    };
    if info.selection != request.selection.as_deref().unwrap_or("window")
        || info.atomic_orbitals != request.atomic_orbitals
        || info.threshold.map(f64::to_bits) != request.threshold.map(f64::to_bits)
        || [
            info.occupations.as_ref(),
            info.projections.as_ref(),
            info.entropies.as_ref(),
        ]
        .iter()
        .flatten()
        .any(|values| values.len() != info.orbitals || values.iter().any(|x| !x.is_finite()))
    {
        return false;
    }
    if matches!(info.selection.as_str(), "window" | "natural")
        && (info.electrons != request.electrons as usize
            || info.orbitals != request.orbitals as usize)
    {
        return false;
    }
    if info.selection == "window"
        && (c.core != (0..info.core_orbitals).collect::<Vec<_>>()
            || c.active
                != (info.core_orbitals..info.core_orbitals + info.orbitals).collect::<Vec<_>>())
    {
        return false;
    }
    match info.selection.as_str() {
        "window" => {
            info.occupations.is_none() && info.entropies.is_none() && info.projections.is_none()
        }
        "natural" => {
            info.occupations.is_some() && info.entropies.is_none() && info.projections.is_none()
        }
        "entropy" => {
            info.occupations.is_some() && info.entropies.is_some() && info.projections.is_none()
        }
        "avas" => {
            info.occupations.is_none() && info.entropies.is_none() && info.projections.is_some()
        }
        _ => false,
    }
}
