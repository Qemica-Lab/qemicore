//! The density-based basis-set correction of a correlated energy:
//! `method.basis_correction` on a closed-shell MP2, CCSD or CCSD(T) job.
//!
//! The method is [`qemicore_corr::dbbsc`], with its own card. This module is
//! the job layer's side of it.
//!
//! # How a job runs
//!
//! A corrected job is its correlated energy job plus the correction: the
//! same document with `method.basis_correction` dropped runs through the
//! ordinary route unchanged, so `energy.scf`, `energy.correlation` and
//! every block of the correlated method are that job's. The restricted
//! Hartree–Fock reference is then reconverged with that job's resolved
//! settings and handed to [`qemicore_corr::dbbsc::run`] with the dense
//! integrals, a quadrature and — when there is one — an auxiliary basis for
//! the CABS singles. The correction is added to `energy.total`; the
//! `basis_correction` block itemises it, and its budget terms are pushed
//! onto `unc`.
//!
//! The frozen core of the correction is the correlated method's
//! (`Resolved::frozen_core` of the job underneath), never a second setting.
//!
//! The quadrature defaults to the `fine` grid — on the `medium` grid the
//! correction of LiH in cc-pVDZ is `1.6e-6` Hartree off — and is written
//! back resolved.
//!
//! The CABS singles need an auxiliary basis: the one named in the block, or
//! the RI correlation-fitting set matched to `method.basis`, as MP2-F12
//! resolves it. Where neither exists the correction is the density part
//! alone and the result says so.
//!
//! # What is refused, and where
//!
//! In `validate_request`, a positive list over the request: every method
//! but MP2, CCSD and CCSD(T); open shells (the CABS singles are closed
//! shell, and the density part of a radical was not measured through a
//! job); every property but the energy; effective core potentials (the
//! sources say nothing about pseudo-valence densities, and the library
//! refuses them); density-fitted, direct and Cholesky routes (the
//! correction reads the dense integrals); PNO, FNO and NAF truncations,
//! ladders and focal points; cells, X2C, solvent, embedding and the
//! contract.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::basis_correction::{BasisCorrectionInfo, BasisCorrectionSpec};
use qemicore_common::schema::f12::CabsInfo;
use qemicore_common::schema::job::{GridSpec, JobSpec};
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::result::{CalcResult, QuadratureGrid, Status};
use qemicore_common::{QError, Result};
use qemicore_corr::dbbsc::{self, DbbscSettings, OnTop};
use qemicore_corr::mp2_f12::Reference;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_scf::rhf;

use crate::execute::Exports;
use crate::post_reference::{finish, invalid, refuse};

/// The block.
pub const FIELD: &str = "method.basis_correction";

/// The one correction offered.
pub const KIND: &str = "dbbsc";

/// The correlated methods the correction is added to.
pub const METHODS: [&str; 3] = ["MP2", "CCSD", "CCSD(T)"];

/// The spellings of the on-top pair density.
pub const ON_TOP: [(&str, OnTop); 2] = [("ueg", OnTop::Ueg), ("extrapolated", OnTop::Extrapolated)];

/// What a corrected result says of itself.
pub const STATEMENT: &str = "The correction is added to the total energy of the correlated \
    method: a PBE-based density functional of the Hartree-Fock density for the correlation \
    energy's basis-set error (Loos, Pradines, Scemama, Toulouse and Giner), plus the CABS singles \
    for the Hartree-Fock energy's when an auxiliary basis is available. It is an estimate, not an \
    extrapolation, and it was checked against an independent evaluation of the same equations \
    only, not against a third-party program. Measured in the library: the error of He in cc-pVDZ \
    falls from +16.1 to +4.1 mEh and of H2 in cc-pVTZ from +2.1 to +0.05 mEh.";

const HINT: &str = "the basis-set correction is wired on a closed-shell all-electron MP2, CCSD \
    or CCSD(T) single-point energy of an isolated molecule on one basis set over the dense \
    integrals, with method.frozen_core and SCF controls only. Drop the named member, or drop \
    method.basis_correction";

/// Members of `method` the route reads.
const METHOD_MEMBERS: [&str; 4] = ["method", "basis", "frozen_core", "basis_correction"];

/// Members of `engine` it reads: the SCF controls. `fock` is read only to
/// be held to the dense array.
const ENGINE_MEMBERS: [&str; 9] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "second_order",
    "stability",
];

/// Whether the job asks for the correction.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.basis_correction.is_some()
}

/// A request resolved against its defaults.
#[derive(Debug, Clone)]
struct Controls {
    on_top: OnTop,
    grid: GridSettings,
    /// The auxiliary basis of the CABS singles, when they are computed.
    auxiliary: Option<String>,
    cabs_threshold: f64,
    /// Why there are no CABS singles, when there are none.
    omitted: Option<String>,
    written: BasisCorrectionSpec,
}

fn member(name: &str) -> String {
    format!("{FIELD}.{name}")
}

#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per member of the block"
)]
fn controls(spec: &JobSpec) -> Result<Controls> {
    let block = spec
        .method
        .basis_correction
        .as_deref()
        .cloned()
        .unwrap_or_default();
    if let Some(kind) = block.kind.as_deref()
        && !kind.trim().eq_ignore_ascii_case(KIND)
    {
        return Err(invalid(
            &member("kind"),
            format!("expected {KIND:?}, the density-based basis-set correction; got {kind:?}"),
        ));
    }
    let on_top = match block.on_top.as_deref() {
        None => OnTop::Ueg,
        Some(name) => ON_TOP
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
            .map(|(_, on_top)| *on_top)
            .ok_or_else(|| {
                invalid(
                    &member("on_top"),
                    format!(
                        "expected \"ueg\" (PBE-UEG, the default) or \"extrapolated\" (PBE-OT); \
                         got {name:?}"
                    ),
                )
            })?,
    };
    let grid = match block.grid.as_ref() {
        None => GridSettings::fine(),
        Some(requested) => {
            crate::settings::resolve_grid(Some(requested)).map_err(|error| match error {
                QError::InvalidInput {
                    field: found,
                    message,
                } => QError::InvalidInput {
                    field: found.replace("engine.grid", &member("grid")),
                    message,
                },
                other => other,
            })?
        }
    };
    let defaults = DbbscSettings::default();
    let named = block
        .ri_basis
        .as_deref()
        .map(|name| {
            qemicore_basis::library::canonical_name(name)
                .map(str::to_owned)
                .map_err(|_| {
                    invalid(
                        &member("ri_basis"),
                        format!(
                            "{name:?} is not a vendored basis; the CABS space is the orbital \
                             basis plus one of {}",
                            crate::settings::RI_FITTING_SETS.join(", ")
                        ),
                    )
                })
        })
        .transpose()?;
    let matched = crate::settings::matching_ri_auxiliary(&spec.method.basis)
        .ok()
        .map(str::to_owned);
    let (auxiliary, omitted) = match (block.cabs_singles, named.or(matched)) {
        (Some(false), set) => {
            if block.ri_basis.is_some() || block.cabs_threshold.is_some() {
                return Err(invalid(
                    &member("cabs_singles"),
                    "ri_basis and cabs_threshold are read by the CABS singles; with \
                     cabs_singles = false they would be accepted and discarded. Remove them",
                ));
            }
            let _ = set;
            (
                None,
                Some(
                    "the job asked for the density correction alone (cabs_singles = false): the \
                     Hartree-Fock basis-set error is not corrected"
                        .to_owned(),
                ),
            )
        }
        (_, Some(set)) => (Some(set), None),
        (Some(true), None) => {
            return Err(invalid(
                &member("ri_basis"),
                format!(
                    "the CABS singles need an auxiliary basis, and no RI set matched to {} is \
                     vendored; name one of {}, or drop cabs_singles for the density correction \
                     alone",
                    spec.method.basis,
                    crate::settings::RI_FITTING_SETS.join(", ")
                ),
            ));
        }
        (None, None) => {
            if block.cabs_threshold.is_some() {
                return Err(invalid(
                    &member("cabs_threshold"),
                    format!(
                        "read by the CABS singles, which this job does not compute: no RI set \
                         matched to {} is vendored and none is named. Remove it, or name \
                         ri_basis",
                        spec.method.basis
                    ),
                ));
            }
            (
                None,
                Some(format!(
                    "no auxiliary basis: no RI set matched to {} is vendored and none was named \
                     (method.basis_correction.ri_basis), so the Hartree-Fock basis-set error is \
                     not corrected",
                    spec.method.basis
                )),
            )
        }
    };
    let cabs_threshold = block.cabs_threshold.unwrap_or(defaults.cabs_threshold);
    if !(cabs_threshold.is_finite() && cabs_threshold > 0.0 && cabs_threshold < 1.0) {
        return Err(invalid(
            &member("cabs_threshold"),
            format!("a finite threshold in (0, 1); got {cabs_threshold}"),
        ));
    }
    let written = BasisCorrectionSpec {
        kind: Some(KIND.to_owned()),
        on_top: Some(
            ON_TOP
                .iter()
                .find(|(_, value)| *value == on_top)
                .map_or("ueg", |(name, _)| name)
                .to_owned(),
        ),
        cabs_singles: Some(auxiliary.is_some()),
        ri_basis: auxiliary.clone(),
        cabs_threshold: auxiliary.as_ref().map(|_| cabs_threshold),
        grid: Some(GridSpec {
            preset: None,
            radial: u32::try_from(grid.radial).ok(),
            angular_degree: Some(grid.angular_degree),
            prune: Some(grid.prune),
        }),
    };
    Ok(Controls {
        on_top,
        grid,
        auxiliary,
        cabs_threshold,
        omitted,
        written,
    })
}

/// The door.
///
/// # Errors
/// [`QError::InvalidInput`] for a member out of range;
/// [`QError::Unsupported`] naming what the correction cannot be combined
/// with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !METHODS.contains(&method.as_str()) {
        return Err(refuse(
            format!("{FIELD} with method.method = {:?}", spec.method.method),
            "the correction is added to a closed-shell MP2, CCSD or CCSD(T) energy on a \
             restricted Hartree-Fock reference; name one of them, or drop the block",
        ));
    }
    if spec.method.ecp.is_some() || crate::ecp::requested(spec) {
        return Err(refuse(
            format!("{FIELD} with an effective core potential"),
            "the correction is defined on all-electron densities: its sources say nothing about \
             pseudo-valence densities, and the method refuses a pseudopotential reference. Drop \
             the block, or run all-electron",
        ));
    }
    if spec.mol.mult != 1 {
        return Err(refuse(
            format!("{FIELD} on an open shell (multiplicity {})", spec.mol.mult),
            "the CABS singles are closed shell only and the density correction of an open shell \
             was not measured through a job; run a closed-shell species, or drop the block",
        ));
    }
    if let Some(member) =
        crate::mp2_variants::outside_single_point(spec, &METHOD_MEMBERS, &ENGINE_MEMBERS)?
    {
        return Err(refuse(format!("{FIELD} on a job with {member}"), HINT));
    }
    if let Some(fock) = spec.engine.fock.as_deref().filter(|fock| *fock != "dense") {
        return Err(refuse(
            format!("{FIELD} on a job with engine.fock = {fock:?}"),
            "the correction reads the dense two-electron integrals, which a fitted, direct or \
             Cholesky route does not keep; drop engine.fock or set it to \"dense\"",
        ));
    }
    controls(spec)?;
    Ok(())
}

/// The correlated energy job the correction is added to.
fn energy_spec(spec: &JobSpec) -> JobSpec {
    let mut energy = spec.clone();
    energy.method.basis_correction = None;
    energy
}

struct Resolved {
    energy: JobSpec,
    canonical: JobSpec,
    controls: Controls,
    settled: crate::settings::Resolved,
}

fn resolve(spec: &JobSpec) -> Result<Resolved> {
    validate_request(spec)?;
    let controls = controls(spec)?;
    let energy = energy_spec(spec);
    let mut canonical = crate::settings::canonical_spec(&energy)?;
    let settled = crate::settings::resolve(&energy)?;
    if !matches!(settled.scf.fock, qemicore_scf::driver::FockBuild::Dense)
        || settled.correlation_auxiliary.is_some()
    {
        return Err(refuse(
            format!(
                "{FIELD} on a job whose integrals settled on a fitted or direct route ({:?})",
                settled.scf.fock
            ),
            "the correction reads the dense two-electron integrals; set engine.fock = \"dense\"",
        ));
    }
    canonical.method.basis_correction = Some(Box::new(controls.written.clone()));
    Ok(Resolved {
        energy,
        canonical,
        controls,
        settled,
    })
}

/// The identity-bearing document of a corrected job.
///
/// # Errors
/// As [`validate_request`], and every refusal of the correlated job.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|r| r.canonical)
}

fn describe(resolved: &Resolved) -> String {
    format!(
        "; then the density-based basis-set correction ({}) on the reconverged RHF density, \
         quadrature ({}, {}), {}",
        resolved.controls.on_top.name(),
        resolved.controls.grid.radial,
        resolved.controls.grid.angular_degree,
        resolved.controls.auxiliary.as_deref().map_or_else(
            || "without CABS singles".to_owned(),
            |set| format!("CABS singles over the orbital basis + {set}")
        )
    )
}

/// Plan a corrected job: the correlated job's plan under this job's
/// identity.
///
/// # Errors
/// As [`canonical`], and the correlated job's planning refusals.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let resolved = resolve(spec)?;
    let mut document = crate::plan::plan_with_ctx(ctx, &resolved.energy)?;
    document.run_id = resolved.canonical.content_hash()?.short();
    document.plan.level = format!("{}+DBBSC", document.plan.level);
    document.plan.rationale.push_str(&describe(&resolved));
    document.spec = resolved.canonical;
    Ok(document)
}

/// Run a corrected job: its correlated energy job, then the correction on
/// the reconverged reference. A correction that fails after the correlated
/// energy was computed is a failed result that keeps that energy.
///
/// # Errors
/// As [`canonical`], and cancellation.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let resolved = resolve(spec)?;
    let id = resolved.canonical.content_hash()?.short();
    let (mut result, exports) = crate::execute::execute_with_exports(ctx, &resolved.energy)?;
    result.run.id.clone_from(&id);
    result.plan.level = format!("{}+DBBSC", result.plan.level);
    result.plan.rationale.push_str(&describe(&resolved));
    if result.status != Status::Fail && result.error.is_none() {
        let stage = ctx.stage("basis_correction");
        match compute(stage.ctx(), &resolved, &result) {
            Ok((info, budget)) => {
                result.energy.total = info.corrected_total;
                result.unc.terms.extend(budget.terms.iter().cloned());
                result.unc.omitted.extend(budget.omitted.iter().cloned());
                result.basis_correction = Some(Box::new(info));
            }
            Err(error @ QError::Cancelled { .. }) => return Err(error),
            Err(error) => {
                result.status = Status::Fail;
                result.error = Some(error);
            }
        }
    }
    finish(&mut result, spec, started);
    Ok((result, exports))
}

fn compute(
    ctx: &Ctx,
    resolved: &Resolved,
    result: &CalcResult,
) -> Result<(
    BasisCorrectionInfo,
    qemicore_common::schema::error_term::Budget,
)> {
    let settled = &resolved.settled;
    let spec = &settled.spec;
    // The frozen core the correlated job reported is the one corrected for.
    let reported = result
        .coupled_cluster
        .as_ref()
        .map(|c| c.frozen_core)
        .or_else(|| result.correlation.as_ref().map(|c| c.frozen_core));
    if reported != Some(settled.frozen_core) {
        return Err(QError::Internal {
            location: "basis_correction::compute".into(),
            message: format!(
                "the correlated job froze {reported:?} orbitals and its settings resolve to {}",
                settled.frozen_core
            ),
        });
    }
    let mol = crate::settings::molecule_of(spec)?;
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let engine = MdEngine::new();
    let scf = rhf::run(ctx, &mol, &basis, &engine, settled.scf)?;
    let eri = engine.eri_dense(ctx, &basis, Screening::default(), Derivative::Value)?;
    let grid = MolecularGrid::build(ctx, &mol, resolved.controls.grid)?;
    let auxiliary = resolved
        .controls
        .auxiliary
        .as_deref()
        .map(|name| BasisSet::build(name, &mol))
        .transpose()?;
    let computed = dbbsc::run(
        ctx,
        Reference {
            molecule: &mol,
            basis: &basis,
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
        },
        &eri,
        &grid,
        auxiliary.as_ref(),
        DbbscSettings {
            on_top: resolved.controls.on_top,
            frozen_core: settled.frozen_core,
            cabs_threshold: resolved.controls.cabs_threshold,
        },
    )?;
    let uncorrected = result.energy.total;
    let info = BasisCorrectionInfo {
        kind: KIND.to_owned(),
        method: spec.method.method.clone(),
        on_top: computed.density.on_top.name().to_owned(),
        density_correction: computed.density.energy,
        cabs_singles: computed.cabs_singles.as_ref().map(|s| s.energy),
        cabs: computed.cabs_singles.as_ref().map(|s| CabsInfo {
            auxiliary: s.cabs.auxiliary.clone(),
            obs_functions: s.cabs.obs_functions,
            ri_functions: s.cabs.ri_functions,
            retained: s.cabs.retained,
            smallest_retained: s.cabs.smallest_retained,
            threshold: s.cabs.threshold,
        }),
        cabs_singles_omitted: resolved.controls.omitted.clone(),
        total: computed.total,
        uncorrected_total: uncorrected,
        corrected_total: uncorrected + computed.total,
        mean_mu: computed.density.mean_mu,
        frozen_core: computed.density.frozen_core,
        grid: QuadratureGrid {
            radial: resolved.controls.grid.radial,
            angular_degree: resolved.controls.grid.angular_degree,
            prune: resolved.controls.grid.prune,
            points: Some(computed.density.points),
            floor: None,
            scheme: None,
            lebedev_rule_points: None,
            product_rule_points: None,
            light_element_radial: None,
        },
        grid_electrons: computed.density.electrons,
        uncorrected_points: computed.density.uncorrected_points,
        statement: STATEMENT.to_owned(),
    };
    Ok((info, computed.budget))
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let fine = GridSettings::fine();
    serde_json::json!({
        "block": FIELD,
        "kinds": [KIND],
        "library": "qemicore_corr::dbbsc",
        "methods": METHODS,
        "request": "method.basis_correction = {kind = \"dbbsc\", on_top = \"ueg\" | \"extrapolated\", cabs_singles, ri_basis, cabs_threshold, grid} on a closed-shell MP2, CCSD or CCSD(T) energy job over the dense integrals; an empty block takes every default",
        "defaults": {
            "on_top": "ueg",
            "grid": {"preset": "fine", "radial": fine.radial, "angular_degree": fine.angular_degree, "prune": fine.prune},
            "cabs_singles": "computed over the named ri_basis, else over the RI set matched to method.basis; left out, and said so, where neither exists",
            "cabs_threshold": DbbscSettings::default().cabs_threshold
        },
        "frozen_core": "the correlated method's own (method.frozen_core), never a second setting",
        "energy": "energy.total is the correlated total plus the correction; energy.scf and energy.correlation are the correlated job's",
        "result": "basis_correction.{kind, method, on_top, density_correction, cabs_singles, cabs, cabs_singles_omitted, total, uncorrected_total, corrected_total, mean_mu, frozen_core, grid, grid_electrons, uncorrected_points, statement}",
        "identity": "the correlated job's canonical document with the resolved block written back; a job without the block is the job it was",
        "refused": "every method but MP2, CCSD and CCSD(T); open shells; every property but the energy; effective core potentials; engine.fock = df or direct, engine.auxiliary, engine.auxiliary_correlation and engine.cholesky_threshold (the correction reads the dense integrals); method.pno, fno_threshold, naf_threshold, focal_point and basis-set ladders; cells, X2C, solvent, embedding, fragmentation and the accuracy contract",
        "statement": STATEMENT
    })
}
