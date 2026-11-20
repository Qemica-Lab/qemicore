//! Closed-shell MP2-F12 jobs: `method.method = "MP2-F12"` with the
//! optional `method.f12` block. **Research track**, labelled so in the
//! capabilities and in every result.
//!
//! The method is [`qemicore_corr::mp2_f12`] (3C(FIX): fixed SP amplitudes,
//! approximation C, the coupling to the conventional doubles, CABS singles)
//! with its own card. This module is the job layer's side of it.
//!
//! # How a job runs
//!
//! An MP2-F12 job is its RHF energy job plus the correlation: the same
//! document with `method.method = "RHF"` and `method.f12` dropped runs
//! through the ordinary route unchanged, so its SCF energy, budget and
//! populations are that job's. The reference is then reconverged with the
//! energy job's resolved settings and handed to `mp2_f12::run` with the
//! auxiliary basis. `energy.correlation` is the MP2-F12 correlation energy
//! (`mp2 + f12 + cabs_singles`), `energy.total` the SCF energy plus it,
//! `correlation` carries the conventional MP2 components and the `f12`
//! block, and the method's budget terms are pushed onto `unc` beside the
//! SCF's own, as an MP2 job's are. The run id is the content hash of the
//! RHF job's canonical document with the method and the resolved block
//! written back.
//!
//! # What is refused, and where
//!
//! In `validate_request`, by name: open shells, frozen core and every
//! other correlated method's control, a functional, every property but the
//! energy, a cell, relativistic and ECP Hamiltonians, solvent, embedding,
//! fragmentation, density fitting or Cholesky factorisation of the
//! reference, distributed builds, the accuracy contract and basis ladders;
//! and `method.f12` on any other method.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::f12::{CabsInfo, F12Info, F12Spec};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{CalcResult, CorrelationInfo, Status};
use qemicore_common::{QError, Result};
use qemicore_corr::mp2_f12::{self, Mp2F12Settings, Reference};
use qemicore_ints::MdEngine;
use qemicore_scf::rhf;

use crate::execute::Exports;
use crate::post_reference::{
    finish, invalid, refuse, refuse_correlation_controls, refuse_other_hamiltonians,
};

/// The method name.
pub const METHOD: &str = "MP2-F12";

/// The approximation, as the result states it.
pub const APPROXIMATION: &str = "3C(FIX): fixed SP amplitudes, approximation C for B, coupling to the conventional doubles, CABS singles; STG-6G geminal";

const SUBJECT: &str = "MP2-F12 (method.method = \"MP2-F12\")";

const HINT: &str = "MP2-F12 here is the research-track closed-shell 3C(FIX) energy of an \
    isolated all-electron molecule on dense integrals in the gas phase; drop the member, or run \
    conventional MP2";

/// Whether the job names MP2-F12.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case(METHOD)
}

/// The request block resolved against its defaults.
struct Controls {
    settings: Mp2F12Settings,
    auxiliary: String,
}

fn controls(spec: &JobSpec) -> Result<Controls> {
    let block = spec.method.f12.as_deref().cloned().unwrap_or_default();
    let defaults = Mp2F12Settings::default();
    let gamma = block.gamma.unwrap_or(defaults.gamma);
    if !(gamma.is_finite() && gamma > 0.0) {
        return Err(invalid(
            "method.f12.gamma",
            format!("a positive finite geminal exponent in inverse Bohr; got {gamma}"),
        ));
    }
    let cabs_threshold = block.cabs_threshold.unwrap_or(defaults.cabs_threshold);
    if !(cabs_threshold.is_finite() && cabs_threshold > 0.0 && cabs_threshold < 1.0) {
        return Err(invalid(
            "method.f12.cabs_threshold",
            format!("a finite threshold in (0, 1); got {cabs_threshold}"),
        ));
    }
    let auxiliary = match block.ri_basis.as_deref() {
        Some(name) => qemicore_basis::library::canonical_name(name)
            .map_err(|_| {
                invalid(
                    "method.f12.ri_basis",
                    format!(
                        "{name:?} is not a vendored basis; the RI space is the orbital basis plus \
                         one of {}",
                        crate::settings::RI_FITTING_SETS.join(", ")
                    ),
                )
            })?
            .to_owned(),
        None => crate::settings::matching_ri_auxiliary(&spec.method.basis)
            .map_err(|_| {
                invalid(
                    "method.f12.ri_basis",
                    format!(
                        "no RI set matched to {} is vendored, and none is assumed; name one of {}",
                        spec.method.basis,
                        crate::settings::RI_FITTING_SETS.join(", ")
                    ),
                )
            })?
            .to_owned(),
    };
    Ok(Controls {
        settings: Mp2F12Settings {
            gamma,
            cabs_threshold,
            frozen_core: None,
        },
        auxiliary,
    })
}

/// The door.
///
/// # Errors
/// [`QError::InvalidInput`] for `method.f12` on another method and for a
/// member out of range; [`QError::Unsupported`] naming what MP2-F12 cannot
/// be combined with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        if spec.method.f12.is_some() {
            return Err(invalid(
                "method.f12",
                format!(
                    "read by method.method = {METHOD:?} and by no other; method.method is {:?}, \
                     and a block accepted and discarded is not offered. Remove it, or name \
                     {METHOD:?}",
                    spec.method.method
                ),
            ));
        }
        return Ok(());
    }
    refuse_other_hamiltonians(spec, SUBJECT, HINT)?;
    if spec.mol.mult != 1 {
        return Err(refuse(
            format!(
                "{SUBJECT} of an open shell (multiplicity {})",
                spec.mol.mult
            ),
            "MP2-F12 here is closed shell only: a restricted Hartree-Fock reference with \
             multiplicity 1",
        ));
    }
    if spec.method.frozen_core.is_some() {
        return Err(refuse(
            format!("{SUBJECT} with a frozen core (method.frozen_core)"),
            "MP2-F12 here correlates every occupied orbital; remove method.frozen_core",
        ));
    }
    refuse_correlation_controls(spec, SUBJECT)?;
    if !spec.method.functional.is_empty()
        || spec.method.xc.is_some()
        || spec.method.dispersion.is_some()
    {
        return Err(refuse(
            format!("{SUBJECT} with a functional or a dispersion correction"),
            "MP2-F12 is a correlation treatment of a Hartree-Fock reference; remove \
             method.functional, method.xc and method.dispersion",
        ));
    }
    if spec.task.prop != "energy" {
        return Err(refuse(
            format!("{SUBJECT} with task.prop = {:?}", spec.task.prop),
            "only the MP2-F12 energy is implemented: no gradient, property or excited state; \
             ask for task.prop = \"energy\"",
        ));
    }
    controls(spec)?;
    Ok(())
}

/// The RHF energy job an MP2-F12 job is built on.
fn energy_spec(spec: &JobSpec) -> JobSpec {
    let mut energy = spec.clone();
    energy.method.method = "RHF".into();
    energy.method.f12 = None;
    energy
}

struct Resolved {
    energy: JobSpec,
    canonical: JobSpec,
    controls: Controls,
}

fn resolve(spec: &JobSpec) -> Result<Resolved> {
    validate_request(spec)?;
    let controls = controls(spec)?;
    let energy = energy_spec(spec);
    let mut canonical = crate::settings::canonical_spec(&energy)?;
    canonical.method.method = METHOD.into();
    canonical.method.f12 = Some(Box::new(F12Spec {
        gamma: Some(controls.settings.gamma),
        ri_basis: Some(controls.auxiliary.clone()),
        cabs_threshold: Some(controls.settings.cabs_threshold),
    }));
    Ok(Resolved {
        energy,
        canonical,
        controls,
    })
}

/// The identity-bearing document of an MP2-F12 job.
///
/// # Errors
/// As [`validate_request`], and every refusal of the RHF job underneath.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|r| r.canonical)
}

fn describe(resolved: &Resolved) -> String {
    format!(
        "; then MP2-F12/3C(FIX) (research track) on the converged RHF reference, geminal \
         exponent {} a.u., RI space = orbital basis + {}",
        resolved.controls.settings.gamma, resolved.controls.auxiliary
    )
}

/// Plan an MP2-F12 job: the RHF job's plan under this job's identity.
///
/// # Errors
/// As [`canonical`], and the RHF job's planning refusals.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let resolved = resolve(spec)?;
    let mut document = crate::plan::plan_with_ctx(ctx, &resolved.energy)?;
    document.run_id = resolved.canonical.content_hash()?.short();
    document.plan.level = format!("{METHOD}/{}", resolved.canonical.method.basis);
    document.plan.rationale.push_str(&describe(&resolved));
    document.spec = resolved.canonical;
    Ok(document)
}

/// Run an MP2-F12 job: its RHF job, then the correlation on the
/// reconverged reference. A correlation step that fails after the SCF
/// converged is a failed result that keeps the SCF energy.
///
/// # Errors
/// As [`canonical`], and cancellation.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let resolved = resolve(spec)?;
    let id = resolved.canonical.content_hash()?.short();
    let (mut result, exports) = crate::execute::execute_with_exports(ctx, &resolved.energy)?;
    result.run.id.clone_from(&id);
    result.plan.level = format!("{METHOD}/{}", resolved.canonical.method.basis);
    result.plan.rationale.push_str(&describe(&resolved));
    if result.status != Status::Fail && result.error.is_none() {
        let stage = ctx.stage("mp2_f12");
        match compute(stage.ctx(), &resolved) {
            Ok(info) => {
                let scf = result.energy.scf;
                result.energy.correlation = Some(info.correlation);
                result.energy.total = scf + info.correlation;
                result.unc.terms.extend(info.budget.terms.iter().cloned());
                result
                    .unc
                    .omitted
                    .extend(info.budget.omitted.iter().cloned());
                result.correlation = Some(CorrelationInfo {
                    frozen_core: 0,
                    same_spin: info.same_spin,
                    opposite_spin: info.opposite_spin,
                    smallest_denominator: info.smallest_denominator,
                    no_pairs: !info.has_pairs,
                    fno: None,
                    f12: Some(Box::new(F12Info {
                        total: scf + info.correlation,
                        ..info.block
                    })),
                    variant: None,
                    double_hybrid: None,
                });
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

/// What the method returned, in the result's terms.
struct Computed {
    correlation: f64,
    same_spin: f64,
    opposite_spin: f64,
    smallest_denominator: f64,
    has_pairs: bool,
    budget: qemicore_common::schema::error_term::Budget,
    block: F12Info,
}

fn compute(ctx: &Ctx, resolved: &Resolved) -> Result<Computed> {
    let settled = crate::settings::resolve(&resolved.energy)?;
    let spec = &settled.spec;
    let mol = crate::settings::molecule_of(spec)?;
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let auxiliary = BasisSet::build(&resolved.controls.auxiliary, &mol)?;
    let scf = rhf::run(ctx, &mol, &basis, &MdEngine::new(), settled.scf)?;
    let computed = mp2_f12::run(
        ctx,
        Reference {
            molecule: &mol,
            basis: &basis,
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
        },
        &auxiliary,
        resolved.controls.settings,
    )?;
    let cabs = &computed.cabs;
    Ok(Computed {
        correlation: computed.correlation,
        same_spin: computed.mp2.same_spin,
        opposite_spin: computed.mp2.opposite_spin,
        smallest_denominator: computed.mp2.smallest_denominator,
        has_pairs: computed.mp2.has_pairs,
        budget: computed.budget.clone(),
        block: F12Info {
            track: "research".into(),
            approximation: APPROXIMATION.into(),
            mp2: computed.mp2.correlation,
            f12: computed.f12,
            ebc_coupling: computed.ebc_coupling,
            cabs_singles: computed.cabs_singles,
            correlation: computed.correlation,
            total: f64::NAN,
            gamma: computed.gamma,
            geminal_deviation: computed.geminal_deviation,
            cabs: CabsInfo {
                auxiliary: cabs.auxiliary.clone(),
                obs_functions: cabs.obs_functions,
                ri_functions: cabs.ri_functions,
                retained: cabs.retained,
                smallest_retained: cabs.smallest_retained,
                threshold: cabs.threshold,
            },
            budget: computed.budget,
        },
    })
}

/// The ways through this module's refusals.
pub(crate) fn remediation(error: &QError, spec: &JobSpec) -> Option<Vec<Remediation>> {
    if !requested(spec) {
        return None;
    }
    let QError::Unsupported { what, .. } = error else {
        return None;
    };
    Some(
        if what.contains("open shell") || what.contains("task.prop") {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/method/method", "MP2")],
                "conventional MP2 of the same job, without the explicitly correlated correction",
            )]
        } else if what.contains("frozen core") {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::remove("/method/frozen_core")],
                "all-electron MP2-F12",
            )]
        } else {
            return None;
        },
    )
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = Mp2F12Settings::default();
    serde_json::json!({
        "track": "research",
        "method": METHOD,
        "request": "method.method = \"MP2-F12\" with optional method.f12 = {gamma (1/bohr), ri_basis, cabs_threshold}; task.prop = \"energy\"",
        "defaults": {"gamma": defaults.gamma, "ri_basis": "the RIFIT set matched to method.basis", "cabs_threshold": defaults.cabs_threshold},
        "ri_bases": crate::settings::RI_FITTING_SETS,
        "approximation": APPROXIMATION,
        "result": "energy.correlation = mp2 + f12 + cabs_singles; correlation.{same_spin, opposite_spin} of the conventional MP2; correlation.f12 = {mp2, f12, ebc_coupling, cabs_singles, correlation, total, gamma, geminal_deviation, cabs, budget}; the method's heuristic budget terms are pushed onto unc",
        "identity": "the RHF energy job's canonical document with method.method and the resolved method.f12 written back",
        "validated": "PySCF 2.13 mp2f12_slow (kinetic energy kept in B) on He and H2 in cc-pVDZ with cc-pVDZ-RIFIT, as 3*C(FIX)",
        "refused": "open shells, frozen core, functionals, every property but the energy, cells, X2C/ECP, solvent, embedding, density fitting or Cholesky factorisation of the reference, the accuracy contract, basis ladders",
        "not_here": "OptRI/CABS basis sets (the RI space is a RIFIT set), approximation B, optimised amplitudes, CCSD(T)-F12, density fitting of the F12 integrals: dense and in-core, tiny molecules only"
    })
}
