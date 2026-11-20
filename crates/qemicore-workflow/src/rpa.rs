//! Direct-RPA and σ-functional jobs: `method.method = "RPA"` with the
//! optional `method.rpa` block.
//!
//! The method is [`qemicore_corr::rpa`], with its own card. This module is
//! the job layer's side of it.
//!
//! # How a job runs
//!
//! An RPA job is its reference's energy job plus the correlation: the same
//! document with `method.method = "RHF"` and `method.rpa` dropped runs
//! through the ordinary route unchanged — Hartree–Fock without
//! `method.functional`, Kohn–Sham with it — so `energy.scf`, the
//! populations and the SCF diagnostics are that job's. The reference is then
//! reconverged with that job's resolved settings and handed to
//! [`qemicore_corr::rpa::run`] over a density fit of the correlation-fitting
//! set matched to the basis, or over a pivoted Cholesky decomposition of the
//! exact integrals.
//!
//! The total energy is the Hartree–Fock energy functional on the reference
//! orbitals plus the correlation energy. For a Hartree–Fock reference the
//! first is the SCF energy. For a Kohn–Sham reference it is evaluated here
//! over the **dense integrals the SCF itself ran on** (`exact_exchange`),
//! not over the correlation fit: the method's own
//! `hartree_fock_energy` over a correlation-fitting set lies about
//! `1.1e-3` Hartree below the exact one on water. The result says which was
//! used.
//!
//! A σ-functional is named by its published set (`method.rpa.sigma`), and
//! the parametrisation is the one published for the job's functional: a set
//! that was not fitted for the orbitals the job converges is refused, never
//! run on other orbitals.
//!
//! `energy.correlation` is the method's correlation energy and
//! `energy.total` the sum above; on a Kohn–Sham reference that is not
//! `energy.scf + energy.correlation`, and the `rpa` block itemises it. The
//! method error of the reference functional is dropped from `unc` (the
//! total is not that functional's energy) and the method's own budget terms
//! are pushed beside the SCF's numerical ones.
//!
//! # What is refused, and where
//!
//! In `validate_request`, a positive list over the request: open shells,
//! every property but the energy, cells, relativistic and ECP Hamiltonians,
//! solvent, embedding, fragmentation, a fitted, direct or factorized
//! reference, frozen-core and truncation controls of other correlated
//! methods, dispersion, ladders and the contract, meta-GGA,
//! range-separated, nonlocal and double-hybrid functionals; and
//! `method.rpa` on any other method.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::TermKind;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::schema::rpa::{RpaInfo, RpaSpec};
use qemicore_common::{QError, Result};
use qemicore_corr::gw;
use qemicore_corr::rpa::{self, Correction, Parametrisation, RpaSettings};
use qemicore_dft::contribution::XcContribution;
use qemicore_ints::two_electron::build_jk;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::rhf;
use qemicore_tensor::dense::Matrix;

use crate::execute::{Exports, select_functional};
use crate::post_reference::{finish, invalid, refuse};

/// The method name.
pub const METHOD: &str = "RPA";

/// The default pivot threshold of a Cholesky interaction, Hartree.
pub const CHOLESKY_THRESHOLD: f64 = 1e-10;

/// How the exchange energy of a Hartree–Fock reference is obtained.
pub const EXCHANGE_FROM_SCF: &str = "the SCF energy of the Hartree-Fock reference: the Hartree-Fock energy functional on its own orbitals";

/// How the exchange energy of a Kohn–Sham reference is obtained.
pub const EXCHANGE_FROM_INTEGRALS: &str = "the Hartree-Fock energy functional evaluated on the Kohn-Sham orbitals over the dense two-electron integrals the SCF ran on, not over the correlation fit of the response";

/// What an RPA result says of itself.
pub const STATEMENT: &str = "The total is the Hartree-Fock energy functional on the reference \
    orbitals plus the correlation energy; on a Kohn-Sham reference it is not energy.scf plus \
    energy.correlation. The direct RPA agrees with PySCF's to 1.6e-10 Hartree on the library's \
    fixtures. The sigma-functionals have no external-program validation here: the published \
    splines are evaluated on the published frequency rule (50 points, scale 2.5 Hartree), which \
    is in effect part of the functional, and their frequency integral converges slowly (a spread \
    of about 2e-5 Hartree between 50 and 34 points on water). RPA correlation energies converge \
    slowly with the orbital basis, which no budget term here estimates.";

const SUBJECT: &str = "RPA (method.method = \"RPA\")";

const HINT: &str = "RPA and the sigma-functionals here are the closed-shell energy of an \
    isolated all-electron molecule on a restricted Hartree-Fock or Kohn-Sham reference (an LDA, \
    GGA or global hybrid in method.functional) converged on dense integrals in the gas phase: \
    task.prop = \"energy\", one basis set, method.rpa, engine.grid and SCF controls only. Drop \
    the named member";

/// Members of `method` the route reads.
const METHOD_MEMBERS: [&str; 4] = ["method", "functional", "basis", "rpa"];

/// Members of `engine` it reads: the SCF controls and the quadrature.
/// `fock` is read only to be held to the dense array.
const ENGINE_MEMBERS: [&str; 10] = [
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "second_order",
    "stability",
    "grid",
];

/// Whether the job names RPA.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.method.trim().eq_ignore_ascii_case(METHOD)
}

/// The interaction the job runs over.
#[derive(Debug, Clone, PartialEq)]
enum Interaction {
    Fitted { auxiliary: String },
    Cholesky { threshold: f64 },
}

/// A request resolved against its defaults.
#[derive(Debug, Clone)]
struct Controls {
    settings: RpaSettings,
    interaction: Interaction,
    /// The reference: `None` for Hartree–Fock, the functional's label for
    /// Kohn–Sham.
    functional: Option<String>,
    written: RpaSpec,
}

/// The parametrisation `name` selects for the reference `functional`.
fn parametrisation(name: &str, functional: Option<&str>) -> Result<Parametrisation> {
    let field = "method.rpa.sigma";
    let cleaned: String = name
        .trim()
        .chars()
        .filter(|c| !matches!(c, 'σ' | '(' | ')' | ' '))
        .collect();
    let cleaned = cleaned
        .strip_prefix("sigma")
        .or_else(|| cleaned.strip_prefix("SIGMA"))
        .unwrap_or(&cleaned)
        .to_owned();
    let (set, named) = match cleaned.split_once('@') {
        Some((set, functional)) => (set.to_owned(), Some(functional.to_owned())),
        None => (cleaned, None),
    };
    let mut sets: Vec<&str> = Vec::new();
    for p in Parametrisation::ALL {
        if !sets.contains(&p.set()) {
            sets.push(p.set());
        }
    }
    if !sets.iter().any(|s| s.eq_ignore_ascii_case(&set)) {
        return Err(invalid(
            field,
            format!(
                "expected a published sigma-functional set, one of {} (optionally as \
                 \"<set>@<functional>\"); got {name:?}",
                sets.join(", ")
            ),
        ));
    }
    let published = |p: &Parametrisation| p.set().eq_ignore_ascii_case(&set);
    let offered = || {
        Parametrisation::ALL
            .iter()
            .filter(|p| published(p))
            .map(|p| p.reference_functional())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let Some(functional) = functional else {
        return Err(refuse(
            format!("{field} = {name:?} on a Hartree-Fock reference"),
            &format!(
                "a sigma-functional is fitted for the orbitals of one functional; the {} set is \
                 published for {}. Name that functional in method.functional, or drop \
                 method.rpa.sigma for the direct RPA",
                set.to_ascii_uppercase(),
                offered()
            ),
        ));
    };
    if let Some(named) = named.as_deref()
        && !named.eq_ignore_ascii_case(functional)
    {
        return Err(refuse(
            format!(
                "{field} = {name:?} on a job whose functional is {functional}: the \
                 parametrisation is for {named} orbitals"
            ),
            "a sigma-functional is run on the orbitals it was fitted for and on no others; \
             name the set alone to take the one published for the job's functional, or change \
             method.functional",
        ));
    }
    Parametrisation::ALL
        .iter()
        .copied()
        .find(|p| published(p) && p.reference_functional().eq_ignore_ascii_case(functional))
        .ok_or_else(|| {
            refuse(
                format!(
                    "{field} = {name:?} on a job whose functional is {functional}: no {} \
                     parametrisation is published for {functional} orbitals",
                    set.to_ascii_uppercase()
                ),
                &format!(
                    "the {} set is published for {}; a sigma-functional is run on the orbitals \
                     it was fitted for and on no others",
                    set.to_ascii_uppercase(),
                    offered()
                ),
            )
        })
}

/// The label of the reference functional, when the job names one it can be
/// run on: an LDA, GGA or global hybrid.
fn reference_functional(spec: &JobSpec) -> Result<Option<String>> {
    if spec.method.functional.trim().is_empty() {
        return Ok(None);
    }
    let functional = spec.method.functional.trim();
    if crate::double_hybrid::named(spec).is_some() || crate::double_hybrid::resembles(functional) {
        return Err(refuse(
            format!("{SUBJECT} on the double hybrid {functional}"),
            "the RPA reference is a Kohn-Sham determinant of an LDA, GGA or global hybrid (PBE, \
             PBE0, B3LYP), or Hartree-Fock",
        ));
    }
    if crate::mean_field::named(spec).is_some() {
        return Err(refuse(
            format!("{SUBJECT} on {functional}"),
            "the RPA reference is a Kohn-Sham determinant of an LDA, GGA or global hybrid (PBE, \
             PBE0, B3LYP), or Hartree-Fock",
        ));
    }
    let Some((label, chosen)) = select_functional(spec, &mut Vec::new())? else {
        return Ok(None);
    };
    let what = if chosen.needs_kinetic() {
        Some("a meta-GGA")
    } else if chosen.range_separation().is_some() {
        Some("a range-separated hybrid")
    } else if chosen.nonlocal_correlation().is_some() {
        Some("nonlocal correlation")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(refuse(
            format!("{SUBJECT} on {label}, {what}"),
            "the RPA reference here was measured on LDA, GGA and global-hybrid orbitals only \
             (the published TPSS parametrisation is therefore not reachable); name PBE, PBE0 or \
             B3LYP, or start from Hartree-Fock",
        ));
    }
    Ok(Some(label))
}

#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per member of the block"
)]
fn controls(spec: &JobSpec) -> Result<Controls> {
    let block = spec.method.rpa.as_deref().cloned().unwrap_or_default();
    let defaults = RpaSettings::default();
    let functional = reference_functional(spec)?;
    let sigma = block
        .sigma
        .as_deref()
        .map(|name| parametrisation(name, functional.as_deref()))
        .transpose()?;
    let quadrature = block.quadrature.map_or(defaults.quadrature, |n| n as usize);
    if !(4..=1000).contains(&quadrature) {
        return Err(invalid(
            "method.rpa.quadrature",
            format!("4 to 1000 Gauss-Legendre points; got {quadrature}"),
        ));
    }
    let scale = block.scale.unwrap_or(defaults.scale);
    if !(scale.is_finite() && scale > 0.0) {
        return Err(invalid(
            "method.rpa.scale",
            format!("a positive finite frequency scale in Hartree; got {scale}"),
        ));
    }
    let frozen_core = block.frozen_core.unwrap_or(0) as usize;
    let matched = crate::settings::matching_ri_auxiliary(&spec.method.basis);
    let default_interaction = if matched.is_ok() { "ri" } else { "cholesky" };
    let interaction_name = block
        .interaction
        .as_deref()
        .unwrap_or(default_interaction)
        .to_ascii_lowercase();
    let interaction = match interaction_name.as_str() {
        "ri" => {
            if block.cholesky_threshold.is_some() {
                return Err(invalid(
                    "method.rpa.cholesky_threshold",
                    "read by interaction = \"cholesky\" and by no other; remove it",
                ));
            }
            let auxiliary = match block.auxiliary.as_deref() {
                Some(name) => qemicore_basis::library::canonical_name(name)
                    .ok()
                    .filter(|n| crate::settings::RI_FITTING_SETS.contains(n))
                    .ok_or_else(|| {
                        invalid(
                            "method.rpa.auxiliary",
                            format!(
                                "{name:?} is not a vendored RI fitting set; name one of {}",
                                crate::settings::RI_FITTING_SETS.join(", ")
                            ),
                        )
                    })?,
                None => matched.map_err(|_| {
                    invalid(
                        "method.rpa.auxiliary",
                        format!(
                            "no RI set matched to {} is vendored, and none is assumed; name one \
                             of {}, or set method.rpa.interaction = \"cholesky\"",
                            spec.method.basis,
                            crate::settings::RI_FITTING_SETS.join(", ")
                        ),
                    )
                })?,
            };
            Interaction::Fitted {
                auxiliary: auxiliary.to_owned(),
            }
        }
        "cholesky" => {
            if block.auxiliary.is_some() {
                return Err(invalid(
                    "method.rpa.auxiliary",
                    "read by interaction = \"ri\" and by no other; remove it",
                ));
            }
            let threshold = block.cholesky_threshold.unwrap_or(CHOLESKY_THRESHOLD);
            if !(threshold.is_finite() && threshold > 0.0 && threshold < 1e-2) {
                return Err(invalid(
                    "method.rpa.cholesky_threshold",
                    format!("a positive pivot threshold below 1e-2 Hartree; got {threshold}"),
                ));
            }
            Interaction::Cholesky { threshold }
        }
        other => {
            return Err(invalid(
                "method.rpa.interaction",
                format!("expected \"ri\" or \"cholesky\"; got {other:?}"),
            ));
        }
    };
    let written = RpaSpec {
        sigma: sigma.map(|p| p.set().to_owned()),
        quadrature: u32::try_from(quadrature).ok(),
        scale: Some(scale),
        frozen_core: u32::try_from(frozen_core).ok(),
        interaction: Some(interaction_name),
        auxiliary: match &interaction {
            Interaction::Fitted { auxiliary } => Some(auxiliary.clone()),
            Interaction::Cholesky { .. } => None,
        },
        cholesky_threshold: match interaction {
            Interaction::Cholesky { threshold } => Some(threshold),
            Interaction::Fitted { .. } => None,
        },
    };
    Ok(Controls {
        settings: RpaSettings {
            quadrature,
            scale,
            quadrature_tolerance: None,
            frozen_core: (frozen_core > 0).then_some(frozen_core),
            correction: sigma.map_or(Correction::None, Correction::Sigma),
        },
        interaction,
        functional,
        written,
    })
}

/// The door.
///
/// # Errors
/// [`QError::InvalidInput`] for `method.rpa` on another method and for a
/// member out of range; [`QError::Unsupported`] naming what RPA cannot be
/// combined with, and a σ-functional that was not fitted for the job's
/// functional.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        if spec.method.rpa.is_some() {
            return Err(invalid(
                "method.rpa",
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
    if spec.mol.mult != 1 {
        return Err(refuse(
            format!(
                "{SUBJECT} of an open shell (multiplicity {})",
                spec.mol.mult
            ),
            "RPA here is closed shell only: a restricted reference with multiplicity 1",
        ));
    }
    if let Some(member) =
        crate::mp2_variants::outside_single_point(spec, &METHOD_MEMBERS, &ENGINE_MEMBERS)?
    {
        return Err(refuse(format!("{SUBJECT} on a job with {member}"), HINT));
    }
    if let Some(fock) = spec.engine.fock.as_deref().filter(|fock| *fock != "dense") {
        return Err(refuse(
            format!("{SUBJECT} on a job with engine.fock = {fock:?}"),
            "the reference is converged on the dense integrals, which the exchange energy and \
             the Cholesky interaction read; drop engine.fock",
        ));
    }
    controls(spec)?;
    Ok(())
}

/// The reference's energy job.
fn energy_spec(spec: &JobSpec) -> JobSpec {
    let mut energy = spec.clone();
    energy.method.method = "RHF".into();
    energy.method.rpa = None;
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
    // The reference must be the dense one whatever the size default says.
    let settled = crate::settings::resolve(&energy)?;
    if !matches!(settled.scf.fock, qemicore_scf::driver::FockBuild::Dense) {
        return Err(refuse(
            format!(
                "{SUBJECT} on a reference whose Fock build keeps no dense two-electron array \
                 ({:?})",
                settled.scf.fock
            ),
            "set engine.fock = \"dense\"",
        ));
    }
    canonical.method.method = METHOD.into();
    canonical.method.rpa = Some(Box::new(controls.written.clone()));
    Ok(Resolved {
        energy,
        canonical,
        controls,
    })
}

/// The identity-bearing document of an RPA job.
///
/// # Errors
/// As [`validate_request`], and every refusal of the reference's job.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|r| r.canonical)
}

/// The method's label on the job's reference: `RPA@HF`, `RPA@PBE`,
/// `σ(S1)@PBE0`.
fn label(controls: &Controls) -> String {
    match &controls.settings.correction {
        Correction::Sigma(p) => p.label(),
        _ => format!("RPA@{}", controls.functional.as_deref().unwrap_or("HF")),
    }
}

fn describe(resolved: &Resolved) -> String {
    let w = &resolved.controls.written;
    format!(
        "; then {} on the converged restricted reference: {} frequency points at scale {} Ha, \
         {} interaction{}",
        label(&resolved.controls),
        resolved.controls.settings.quadrature,
        resolved.controls.settings.scale,
        w.interaction.as_deref().unwrap_or("ri"),
        w.auxiliary
            .as_deref()
            .map_or_else(String::new, |set| format!(" over {set}"))
    )
}

/// Plan an RPA job: the reference job's plan under this job's identity.
///
/// # Errors
/// As [`canonical`], and the reference job's planning refusals.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let resolved = resolve(spec)?;
    let mut document = crate::plan::plan_with_ctx(ctx, &resolved.energy)?;
    document.run_id = resolved.canonical.content_hash()?.short();
    document.plan.level = format!(
        "{}/{}",
        label(&resolved.controls),
        resolved.canonical.method.basis
    );
    document.plan.rationale.push_str(&describe(&resolved));
    document.spec = resolved.canonical;
    Ok(document)
}

/// Run an RPA job: its reference's energy job, then the correlation on the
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
    result.plan.level = format!(
        "{}/{}",
        label(&resolved.controls),
        resolved.canonical.method.basis
    );
    result.plan.rationale.push_str(&describe(&resolved));
    if result.status != Status::Fail && result.error.is_none() {
        let stage = ctx.stage("rpa");
        match compute(stage.ctx(), &resolved) {
            Ok((info, budget)) => {
                result.energy.correlation = Some(info.correlation);
                result.energy.total = info.total;
                // The total is not the reference functional's energy: its
                // method term does not describe it.
                result.unc.terms.retain(|t| t.kind != TermKind::Method);
                result.unc.terms.extend(budget.terms.iter().cloned());
                result.unc.omitted.extend(budget.omitted.iter().cloned());
                result.unc.omitted.push(
                    "orbital-basis incompleteness of the RPA correlation energy: not estimated; \
                     RPA correlation energies converge slowly with the basis"
                        .into(),
                );
                result.rpa = Some(Box::new(info));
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

/// The Hartree–Fock energy functional of a closed-shell density over the
/// dense integrals, nuclear repulsion included:
/// `Tr[D h] + ½ Tr[D (J[D] − ½ K[D])] + E_nuc` with `D` the total density.
///
/// # Errors
/// As [`build_jk`].
pub(crate) fn exact_exchange(
    ctx: &Ctx,
    density: &Matrix<f64>,
    core_hamiltonian: &Matrix<f64>,
    eri: &[f64],
    nuclear_repulsion: f64,
) -> Result<f64> {
    let (j, k) = build_jk(ctx, density, eri)?;
    let n = density.rows();
    let (mut one, mut two) = (0.0, 0.0);
    for mu in 0..n {
        for nu in 0..n {
            let d = density.get(mu, nu);
            one += d * core_hamiltonian.get(mu, nu);
            two += d * (j.get(mu, nu) - 0.5 * k.get(mu, nu));
        }
    }
    Ok(one + 0.5 * two + nuclear_repulsion)
}

fn compute(
    ctx: &Ctx,
    resolved: &Resolved,
) -> Result<(RpaInfo, qemicore_common::schema::error_term::Budget)> {
    let settled = crate::settings::resolve(&resolved.energy)?;
    let spec = &settled.spec;
    let mol = crate::settings::molecule_of(spec)?;
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let engine = MdEngine::new();
    let functional = select_functional(spec, &mut Vec::new())?;
    let (reference_label, xc) = match functional {
        Some((label, f)) => (
            format!("RKS/{label}"),
            Some(XcContribution::new(
                ctx,
                &mol,
                &basis,
                f,
                settled.grid.unwrap_or_default(),
            )?),
        ),
        None => ("RHF".to_owned(), None),
    };
    let scf = rhf::run_with(
        ctx,
        &mol,
        &basis,
        &engine,
        settled.scf,
        xc.as_ref().map(|c| c as &dyn FockContribution),
    )?;
    let eri = engine.eri_dense(ctx, &basis, Screening::default(), Derivative::Value)?;
    let (exchange_energy, exchange_source) = if xc.is_some() {
        let h_core = crate::execute::core_hamiltonian(ctx, engine, &basis, &mol)?;
        (
            exact_exchange(ctx, &scf.density, &h_core, &eri, scf.energy_nuclear)?,
            EXCHANGE_FROM_INTEGRALS,
        )
    } else {
        (scf.energy_total, EXCHANGE_FROM_SCF)
    };
    let nbf = basis.n_functions();
    let fitted;
    let decomposed;
    let interaction = match &resolved.controls.interaction {
        Interaction::Fitted { auxiliary } => {
            let aux = BasisSet::build(auxiliary, &mol)?;
            fitted = qemicore_ints::df::fit(ctx, &basis, &aux)?;
            gw::Interaction::fitted(&fitted, auxiliary)
        }
        Interaction::Cholesky { threshold } => {
            decomposed = qemicore_ints::cholesky::decompose(ctx, &eri, nbf, *threshold)?;
            gw::Interaction::cholesky(&decomposed, *threshold)
        }
    };
    drop(eri);
    let computed = rpa::run(
        ctx,
        interaction,
        rpa::Reference {
            coefficients: &scf.coefficients,
            orbital_energies: &scf.orbital_energies,
            occupied: scf.n_occupied,
            unpaired: 0,
            exchange_energy,
        },
        &resolved.controls.settings,
    )?;
    let info = RpaInfo {
        functional: computed.functional.clone(),
        reference: reference_label,
        exchange_energy: computed.exchange_energy,
        exchange_source: exchange_source.to_owned(),
        rpa_correlation: computed.rpa_correlation,
        sigma_correction: computed.sigma_correction,
        correlation: computed.correlation,
        total: computed.total,
        quadrature: computed.quadrature,
        check_quadrature: computed.check_quadrature,
        scale: resolved.controls.settings.scale,
        quadrature_spread: computed.quadrature_spread,
        largest_eigenvalue: computed.largest_eigenvalue,
        frozen_core: computed.frozen_core,
        interaction: computed.interaction.clone(),
        rank: computed.rank,
        statement: STATEMENT.to_owned(),
    };
    Ok((info, computed.budget))
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = RpaSettings::default();
    let sets: Vec<serde_json::Value> = Parametrisation::ALL
        .iter()
        .map(|p| {
            serde_json::json!({
                "set": p.set(),
                "functional": p.reference_functional(),
                "label": p.label()
            })
        })
        .collect();
    serde_json::json!({
        "method": METHOD,
        "library": "qemicore_corr::rpa",
        "request": "method.method = \"RPA\" with task.prop = \"energy\"; the reference is Hartree-Fock without method.functional and Kohn-Sham with it; optional method.rpa = {sigma, quadrature, scale, frozen_core, interaction = \"ri\" | \"cholesky\", auxiliary, cholesky_threshold}",
        "sigma_functionals": {
            "selector": "method.rpa.sigma names the published set (P1, W1, S1, S2), optionally as <set>@<functional>; the parametrisation run is the one published for the job's functional",
            "parametrisations": sets,
            "refused": "a set that is not published for the job's functional, a label naming another functional, and any set on a Hartree-Fock reference; the TPSS parametrisation is not reachable (meta-GGA references are refused)",
            "validation": "no external-program validation: the published splines on the published frequency rule"
        },
        "defaults": {
            "quadrature": defaults.quadrature,
            "scale": defaults.scale,
            "frozen_core": 0,
            "interaction": "ri over the RIFIT set matched to method.basis, else cholesky",
            "cholesky_threshold": CHOLESKY_THRESHOLD
        },
        "exchange_energy": {
            "hartree_fock_reference": EXCHANGE_FROM_SCF,
            "kohn_sham_reference": EXCHANGE_FROM_INTEGRALS
        },
        "result": "rpa.{functional, reference, exchange_energy, exchange_source, rpa_correlation, sigma_correction, correlation, total, quadrature, check_quadrature, scale, quadrature_spread, largest_eigenvalue, frozen_core, interaction, rank, statement}; energy.correlation and energy.total are the method's, energy.scf the reference's",
        "identity": "the reference job's canonical document with the method and the resolved method.rpa written back",
        "references": ["RHF", "RKS with an LDA, GGA or global hybrid"],
        "refused": "open shells, every property but the energy, cells, X2C and ECP Hamiltonians, solvent, embedding, fragmentation, a fitted, direct or factorized reference, method.frozen_core and the truncation controls of other correlated methods, dispersion, basis-set ladders, the accuracy contract, meta-GGA, range-separated, nonlocal and double-hybrid functionals",
        "statement": STATEMENT
    })
}
