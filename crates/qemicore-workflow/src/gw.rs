//! Molecular G₀W₀ jobs: `task.prop = "gw"` without a cell, with the optional
//! `task.gw` block and its Bethe–Salpeter excitations. **Research track**,
//! labelled so in the capabilities and in every result.
//!
//! The methods are [`qemicore_corr::gw`] and [`qemicore_corr::bse`], each
//! with its own card; a plane-wave cell's `task.prop = "gw"` is
//! `crate::periodic::plane_wave`'s (`qemicore_wannier::gw`). This module is
//! the job layer's side of the molecular pair.
//!
//! # How a job runs
//!
//! A G₀W₀ job is its energy job plus the quasiparticles: the same document
//! with `task.prop = "energy"` and `task.gw` dropped runs through the
//! ordinary route unchanged. The reference is then reconverged with that
//! job's resolved settings, and the caller's half of
//! [`qemicore_corr::gw::Reference`] is built here, as the method's
//! documentation asks: `⟨p|Σ^x|p⟩ = ⟨p|−K|p⟩` from the exact integrals, and
//! `⟨p|v^mf|p⟩` the potential the reference was converged in — `−K` for
//! Hartree–Fock, `v_xc` for a semilocal functional and `v_xc + α(−K)` for a
//! global hybrid with exact-exchange fraction `α`. The interaction is the
//! density fit over the RIFIT set matched to the basis, or a pivoted
//! Cholesky decomposition of the exact integrals. The Bethe–Salpeter
//! equation, when asked for, takes the whole spectrum with the computed
//! levels at their quasiparticle energies and every other level shifted
//! rigidly ([`qemicore_corr::gw::GwResult::spectrum`]).
//!
//! The energy, `unc` and populations are the energy job's; each
//! quasiparticle and excitation carries its own budget under `gw`, which is
//! never summed into `unc`.
//!
//! # What is refused, and where
//!
//! In `validate_request`, by name: open shells and unrestricted
//! references, correlated methods, meta-GGA, range-separated and nonlocal
//! functionals, a dispersion correction, every Hamiltonian but the
//! all-electron non-relativistic one in the gas phase on exact integrals,
//! the accuracy contract, basis ladders, and `task.gw` on any other job or
//! on a cell. Self-consistency beyond G₀W₀ is not offered.

use std::time::Instant;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::gw::{
    BseExcitationInfo, BseInfo, BseSpec, GwResult, GwSpec, QuasiparticleInfo, Spin,
};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::{QError, Result};
use qemicore_corr::{bse, gw};
use qemicore_dft::contribution::XcContribution;
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, Screening, eri_index};
use qemicore_scf::fock::{Density, FockContribution};
use qemicore_scf::rhf;
use qemicore_tensor::dense::Matrix;

use crate::execute::{Exports, select_functional};
use crate::post_reference::{
    finish, invalid, refuse, refuse_correlated_methods, refuse_correlation_controls,
    refuse_other_hamiltonians,
};

/// The property.
pub const PROPERTY: &str = "gw";

/// The default pivot threshold of a Cholesky interaction, Hartree.
pub const CHOLESKY_THRESHOLD: f64 = 1e-10;

/// Largest number of BSE states a job may ask for.
pub const MAX_BSE_STATES: usize = 50;

/// What no budget of a molecular G₀W₀ result estimates.
pub const OMITTED: [&str; 2] = [
    "orbital-basis incompleteness: quasiparticle energies converge slowly with the basis (tenths of an eV between double and quadruple zeta for a molecular IP); not estimated",
    "self-consistency beyond G0W0 and vertex corrections: the one-shot starting-point dependence is the method term, heuristic",
];

const SUBJECT: &str = "molecular G0W0 (task.prop = \"gw\")";

const HINT: &str = "molecular G0W0 here is the research-track one-shot calculation on a \
    closed-shell RHF or RKS reference of an isolated all-electron molecule on dense integrals in \
    the gas phase; drop the member";

/// Whether the job asks for molecular G₀W₀.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == PROPERTY && spec.cell.is_none()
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
    settings: gw::GwSettings,
    interaction: Interaction,
    bse: Option<bse::BseSettings>,
    written: GwSpec,
}

fn word(field: &str, value: Option<&str>, default: &str, allowed: &[&str]) -> Result<String> {
    let value = value.unwrap_or(default).to_ascii_lowercase();
    if allowed.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(invalid(
            field,
            format!("expected one of {}; got {value:?}", allowed.join(", ")),
        ))
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per member of the block"
)]
fn controls(spec: &JobSpec) -> Result<Controls> {
    let block = spec.task.gw.as_deref().cloned().unwrap_or_default();
    let frequency = word(
        "task.gw.frequency",
        block.frequency.as_deref(),
        "ac",
        &["ac", "exact"],
    )?;
    let solution = word(
        "task.gw.solution",
        block.solution.as_deref(),
        "iterative",
        &["iterative", "linearised"],
    )?;
    let orbitals_name = word(
        "task.gw.orbitals",
        block.orbitals.as_deref(),
        "frontier",
        &["frontier", "all", "selected"],
    )?;
    let orbitals = match (orbitals_name.as_str(), block.selected.as_ref()) {
        ("selected", Some(list)) if !list.is_empty() => {
            let mut sorted = list.clone();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() != list.len() {
                return Err(invalid(
                    "task.gw.selected",
                    "an orbital is named twice".to_owned(),
                ));
            }
            gw::Orbitals::Selected(sorted)
        }
        ("selected", _) => {
            return Err(invalid(
                "task.gw.selected",
                "orbitals = \"selected\" needs a non-empty list of zero-based MO indices"
                    .to_owned(),
            ));
        }
        (_, Some(_)) => {
            return Err(invalid(
                "task.gw.selected",
                "read by orbitals = \"selected\" and by no other; remove it".to_owned(),
            ));
        }
        ("all", None) => gw::Orbitals::All,
        _ => gw::Orbitals::Frontier,
    };
    let frozen_core = block.frozen_core.unwrap_or(0);
    let default_interaction = if crate::settings::matching_ri_auxiliary(&spec.method.basis).is_ok()
    {
        "ri"
    } else {
        "cholesky"
    };
    let interaction_name = word(
        "task.gw.interaction",
        block.interaction.as_deref(),
        default_interaction,
        &["ri", "cholesky"],
    )?;
    let interaction = if interaction_name == "ri" {
        if block.cholesky_threshold.is_some() {
            return Err(invalid(
                "task.gw.cholesky_threshold",
                "read by interaction = \"cholesky\" and by no other; remove it".to_owned(),
            ));
        }
        let auxiliary = match block.auxiliary.as_deref() {
            Some(name) => qemicore_basis::library::canonical_name(name)
                .ok()
                .filter(|n| crate::settings::RI_FITTING_SETS.contains(n))
                .ok_or_else(|| {
                    invalid(
                        "task.gw.auxiliary",
                        format!(
                            "{name:?} is not a vendored RI fitting set; name one of {}",
                            crate::settings::RI_FITTING_SETS.join(", ")
                        ),
                    )
                })?,
            None => crate::settings::matching_ri_auxiliary(&spec.method.basis)?,
        };
        Interaction::Fitted {
            auxiliary: auxiliary.to_owned(),
        }
    } else {
        if block.auxiliary.is_some() {
            return Err(invalid(
                "task.gw.auxiliary",
                "read by interaction = \"ri\" and by no other; remove it".to_owned(),
            ));
        }
        let threshold = block.cholesky_threshold.unwrap_or(CHOLESKY_THRESHOLD);
        if !(threshold.is_finite() && threshold > 0.0 && threshold < 1e-2) {
            return Err(invalid(
                "task.gw.cholesky_threshold",
                format!("a positive pivot threshold below 1e-2 Hartree; got {threshold}"),
            ));
        }
        Interaction::Cholesky { threshold }
    };
    let bse = match block.bse {
        None => None,
        Some(given) => {
            let defaults = bse::BseSettings::default();
            let states = given.nstates.unwrap_or(defaults.states);
            if states == 0 || states > MAX_BSE_STATES {
                return Err(invalid(
                    "task.gw.bse.nstates",
                    format!("1 to {MAX_BSE_STATES} states; got {states}"),
                ));
            }
            let spin = given.spin.unwrap_or(Spin::Singlet);
            Some(bse::BseSettings {
                spin: match spin {
                    Spin::Singlet => bse::Spin::Singlet,
                    Spin::Triplet => bse::Spin::Triplet,
                },
                tamm_dancoff: given.tda.unwrap_or(defaults.tamm_dancoff),
                states,
                frozen_core: (frozen_core > 0).then_some(frozen_core),
                screening: bse::Screening::Static,
            })
        }
    };
    let settings = gw::GwSettings {
        frequency: if frequency == "exact" {
            gw::Frequency::Exact
        } else {
            gw::Frequency::AnalyticContinuation(gw::Continuation::default())
        },
        orbitals: orbitals.clone(),
        solution: if solution == "linearised" {
            gw::Solution::Linearised
        } else {
            gw::Solution::Iterative
        },
        frozen_core: (frozen_core > 0).then_some(frozen_core),
        ..gw::GwSettings::default()
    };
    let written = GwSpec {
        frequency: Some(frequency),
        orbitals: Some(orbitals_name),
        selected: match orbitals {
            gw::Orbitals::Selected(list) => Some(list),
            _ => None,
        },
        solution: Some(solution),
        frozen_core: Some(frozen_core),
        interaction: Some(interaction_name),
        auxiliary: match &interaction {
            Interaction::Fitted { auxiliary } => Some(auxiliary.clone()),
            Interaction::Cholesky { .. } => None,
        },
        cholesky_threshold: match interaction {
            Interaction::Cholesky { threshold } => Some(threshold),
            Interaction::Fitted { .. } => None,
        },
        bse: bse.map(|b| BseSpec {
            tda: Some(b.tamm_dancoff),
            nstates: Some(b.states),
            spin: Some(match b.spin {
                bse::Spin::Singlet => Spin::Singlet,
                bse::Spin::Triplet => Spin::Triplet,
            }),
        }),
    };
    Ok(Controls {
        settings,
        interaction,
        bse,
        written,
    })
}

/// The functional of a Kohn–Sham start, when there is one: LDA, GGA or a
/// global hybrid. Returns its exact-exchange fraction.
fn functional_fraction(spec: &JobSpec) -> Result<Option<f64>> {
    if spec.method.functional.is_empty() && spec.method.xc.is_none() {
        return Ok(None);
    }
    if crate::mean_field::named(spec).is_some() {
        return Err(refuse(
            format!("{SUBJECT} on {}", spec.method.functional),
            "the G0W0 start takes an LDA, GGA or global-hybrid reference (PBE, PBE0, B3LYP)",
        ));
    }
    let Some((label, functional)) = select_functional(spec, &mut Vec::new())? else {
        return Ok(None);
    };
    let what = if functional.needs_kinetic() {
        Some("a meta-GGA")
    } else if functional.range_separation().is_some() {
        Some("a range-separated hybrid")
    } else if functional.nonlocal_correlation().is_some() {
        Some("nonlocal correlation")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(refuse(
            format!("{SUBJECT} on {label}, {what}"),
            "the mean-field potential v^mf is built for an LDA or GGA functional with a global \
             exact-exchange fraction; name PBE, PBE0 or B3LYP, or start from Hartree-Fock",
        ));
    }
    Ok(Some(functional.exact_exchange()))
}

/// The door.
///
/// # Errors
/// [`QError::InvalidInput`] for an orphaned block and for a member out of
/// range; [`QError::Unsupported`] naming what G₀W₀ cannot be combined with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if spec.task.gw.is_some() && !requested(spec) {
        return Err(invalid(
            "task.gw",
            if spec.cell.is_some() {
                "the controls of a molecular G0W0 job; a plane-wave cell's are cell.gw".to_owned()
            } else {
                format!(
                    "read by task.prop = {PROPERTY:?} and by no other; task.prop is {:?}, and a \
                     block accepted and discarded is not offered. Remove it, or ask for \
                     {PROPERTY:?}",
                    spec.task.prop
                )
            },
        ));
    }
    if !requested(spec) {
        return Ok(());
    }
    refuse_other_hamiltonians(spec, SUBJECT, HINT)?;
    refuse_correlated_methods(
        spec,
        SUBJECT,
        "G0W0 here starts from a Hartree-Fock or Kohn-Sham determinant: method.method = \"HF\" \
         or \"RHF\", with method.functional for Kohn-Sham",
    )?;
    refuse_correlation_controls(spec, SUBJECT)?;
    let method = spec.method.method.to_ascii_uppercase();
    if spec.mol.mult != 1 || matches!(method.as_str(), "UHF" | "ROHF") {
        return Err(refuse(
            format!("{SUBJECT} of an open shell or an unrestricted reference"),
            "G0W0 and the BSE here are closed shell: a restricted reference with multiplicity 1",
        ));
    }
    if spec.method.dispersion.is_some() {
        return Err(refuse(
            format!("{SUBJECT} with a dispersion correction"),
            "a dispersion correction moves the energy, not the orbitals the quasiparticles are \
             built from; remove method.dispersion",
        ));
    }
    functional_fraction(spec)?;
    controls(spec)?;
    Ok(())
}

fn energy_spec(spec: &JobSpec) -> JobSpec {
    let mut energy = spec.clone();
    energy.task.prop = "energy".into();
    energy.task.gw = None;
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
    canonical.task.prop = PROPERTY.into();
    canonical.task.gw = Some(Box::new(controls.written.clone()));
    Ok(Resolved {
        energy,
        canonical,
        controls,
    })
}

/// The identity-bearing document of a G₀W₀ job.
///
/// # Errors
/// As [`validate_request`], and every refusal of the energy job.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|r| r.canonical)
}

fn describe(resolved: &Resolved) -> String {
    let w = &resolved.controls.written;
    format!(
        "; then one-shot G0W0 (research track, {} frequency, {} solution, {} orbitals, {} \
         interaction){}",
        w.frequency.as_deref().unwrap_or("ac"),
        w.solution.as_deref().unwrap_or("iterative"),
        w.orbitals.as_deref().unwrap_or("frontier"),
        w.interaction.as_deref().unwrap_or("ri"),
        match &resolved.controls.bse {
            Some(b) => format!(
                " and {} {} BSE state(s){}",
                b.states,
                match b.spin {
                    bse::Spin::Singlet => "singlet",
                    bse::Spin::Triplet => "triplet",
                },
                if b.tamm_dancoff {
                    " (Tamm-Dancoff)"
                } else {
                    ""
                }
            ),
            None => String::new(),
        }
    )
}

/// Plan a G₀W₀ job: the energy job's plan under this job's identity.
///
/// # Errors
/// As [`canonical`], and the energy job's planning refusals.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let resolved = resolve(spec)?;
    let mut document = crate::plan::plan_with_ctx(ctx, &resolved.energy)?;
    document.run_id = resolved.canonical.content_hash()?.short();
    document.plan.rationale.push_str(&describe(&resolved));
    document.spec = resolved.canonical;
    Ok(document)
}

/// Run a G₀W₀ job: its energy job, then the quasiparticles (and the BSE)
/// on the reconverged reference. A step that fails after the SCF converged
/// is a failed result that keeps the energy.
///
/// # Errors
/// As [`canonical`], and cancellation.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let resolved = resolve(spec)?;
    let id = resolved.canonical.content_hash()?.short();
    let (mut result, exports) = crate::execute::execute_with_exports(ctx, &resolved.energy)?;
    result.run.id.clone_from(&id);
    result.plan.rationale.push_str(&describe(&resolved));
    if result.status != Status::Fail && result.error.is_none() {
        let stage = ctx.stage("g0w0");
        match compute(stage.ctx(), &resolved) {
            Ok(block) => result.gw = Some(Box::new(block)),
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

/// `−K` in the atomic-orbital basis from the dense integrals:
/// `K_μν = Σ_λσ (μλ|νσ) D_λσ`, `D = Σ_i C_λi C_σi` over the occupied
/// orbitals.
fn minus_exchange(eri: &[f64], c: &Matrix<f64>, occupied: usize) -> Matrix<f64> {
    let n = c.rows();
    let mut d = vec![0.0; n * n];
    for l in 0..n {
        for s in 0..n {
            d[l * n + s] = (0..occupied).map(|i| c.get(l, i) * c.get(s, i)).sum();
        }
    }
    let mut k = Matrix::zeros(n, n);
    for m in 0..n {
        for v in 0..n {
            let mut sum = 0.0;
            for l in 0..n {
                for s in 0..n {
                    sum += eri[eri_index(n, m, l, v, s)] * d[l * n + s];
                }
            }
            k.set(m, v, -sum);
        }
    }
    k
}

fn budget_of(
    budget: &qemicore_common::schema::error_term::Budget,
) -> qemicore_common::schema::error_term::Budget {
    budget.clone()
}

#[allow(
    clippy::too_many_lines,
    reason = "the reference, the interaction, then the record"
)]
fn compute(ctx: &Ctx, resolved: &Resolved) -> Result<GwResult> {
    let settled = crate::settings::resolve(&resolved.energy)?;
    let spec = &settled.spec;
    let mol = crate::settings::molecule_of(spec)?;
    let basis = BasisSet::build(&spec.method.basis, &mol)?;
    let engine = MdEngine::new();
    let functional = select_functional(spec, &mut Vec::new())?;
    let (label, xc) = match functional {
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
    let k = minus_exchange(&eri, &scf.coefficients, scf.n_occupied);
    let exchange = gw::diagonal(&k, &scf.coefficients)?;
    let potential = match &xc {
        None => exchange.clone(),
        Some(xc) => {
            let evaluated = xc.evaluate(ctx, &Density::Restricted(&scf.density))?;
            let vxc = evaluated.fock.ok_or_else(|| QError::Internal {
                location: "gw::compute".into(),
                message: "the functional returned no potential".into(),
            })?;
            let mut v = gw::diagonal(vxc.alpha(), &scf.coefficients)?;
            let alpha = xc.exact_exchange();
            if alpha != 0.0 {
                for (v, x) in v.iter_mut().zip(&exchange) {
                    *v += alpha * x;
                }
            }
            v
        }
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
    let reference = gw::Reference {
        coefficients: &scf.coefficients,
        orbital_energies: &scf.orbital_energies,
        occupied: scf.n_occupied,
        unpaired: 0,
        potential: &potential,
        exchange: Some(&exchange),
    };
    let computed = gw::run(ctx, interaction, reference, &resolved.controls.settings)?;
    let bse = match &resolved.controls.bse {
        None => None,
        Some(settings) => {
            let spectrum = computed.spectrum(&scf.orbital_energies, scf.n_occupied);
            let excited = bse::run(
                ctx,
                interaction,
                bse::Reference {
                    coefficients: &scf.coefficients,
                    orbital_energies: &scf.orbital_energies,
                    quasiparticle_energies: &spectrum,
                    occupied: scf.n_occupied,
                    unpaired: 0,
                },
                settings,
            )?;
            Some(BseInfo {
                spin: match excited.spin {
                    bse::Spin::Singlet => "singlet",
                    bse::Spin::Triplet => "triplet",
                }
                .into(),
                tda: excited.tamm_dancoff,
                dimension: excited.dimension,
                quasiparticle_gap: excited.quasiparticle_gap,
                diagonal: "computed levels at their quasiparticle energies; every other occupied level shifted by the highest computed occupied level's shift and every other virtual by the lowest computed virtual's (scissor)".into(),
                excitations: excited
                    .excitations
                    .iter()
                    .map(|x| BseExcitationInfo {
                        energy: x.energy,
                        hole: x.hole,
                        particle: x.particle,
                        weight: x.weight,
                        budget: budget_of(&x.budget),
                    })
                    .collect(),
            })
        }
    };
    let written = &resolved.controls.written;
    Ok(GwResult {
        track: "research".into(),
        reference: label,
        frequency: written.frequency.clone().unwrap_or_default(),
        solution: written.solution.clone().unwrap_or_default(),
        interaction: computed.interaction.clone(),
        rank: computed.rank,
        frozen_core: computed.frozen_core,
        quasiparticles: computed
            .quasiparticles
            .iter()
            .map(|q| QuasiparticleInfo {
                orbital: q.orbital,
                mean_field: q.mean_field,
                exchange: q.exchange,
                potential: q.potential,
                correlation: q.correlation,
                energy: q.energy,
                renormalisation: q.renormalisation,
                iterations: q.iterations,
                budget: budget_of(&q.budget),
            })
            .collect(),
        ionisation_potential: computed.ionisation_potential,
        electron_affinity: computed.electron_affinity,
        lowest_excitation: computed.lowest_excitation,
        bse,
        omitted: OMITTED.iter().map(|s| (*s).to_owned()).collect(),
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
        if what.contains("range-separated") || what.contains("meta-GGA") {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/method/functional", "PBE0")],
                "G0W0 on a global-hybrid (PBE0) start",
            )]
        } else if what.contains("open shell") {
            vec![Remediation::alternative(
                "UNSUPPORTED",
                "a closed-shell species (mol.mult = 1) with method.method = \"RHF\"",
                "a closed-shell reference to build quasiparticles on",
            )]
        } else {
            return None;
        },
    )
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let bse_defaults = bse::BseSettings::default();
    let continuation = gw::Continuation::default();
    serde_json::json!({
        "track": "research",
        "property": PROPERTY,
        "request": "task.prop = \"gw\" on a molecule, with optional task.gw = {frequency = \"ac\" | \"exact\", orbitals = \"frontier\" | \"all\" | \"selected\" (with selected = [MO indices]), solution = \"iterative\" | \"linearised\", frozen_core, interaction = \"ri\" | \"cholesky\", auxiliary, cholesky_threshold, bse = {tda, nstates, spin = \"singlet\" | \"triplet\"}}",
        "defaults": {
            "frequency": "ac", "orbitals": "frontier", "solution": "iterative", "frozen_core": 0,
            "interaction": "ri over the RIFIT set matched to method.basis, else cholesky",
            "cholesky_threshold": CHOLESKY_THRESHOLD,
            "continuation": {"quadrature": continuation.quadrature, "pade_points": continuation.pade_points},
            "bse": {"tda": bse_defaults.tamm_dancoff, "nstates": bse_defaults.states, "spin": "singlet"}
        },
        "max_bse_states": MAX_BSE_STATES,
        "references": ["RHF", "RKS with an LDA, GGA or global hybrid"],
        "potential": "v^mf = -K (Hartree-Fock), v_xc (semilocal), v_xc + alpha(-K) (global hybrid); Sigma^x = -K from the exact integrals",
        "result": "gw.{reference, frequency, solution, interaction, rank, frozen_core, quasiparticles[{orbital, mean_field, exchange, potential, correlation, energy, renormalisation, iterations, budget}], ionisation_potential, electron_affinity, lowest_excitation, bse{spin, tda, dimension, quasiparticle_gap, excitations[{energy, hole, particle, weight, budget}]}, omitted}; the energy, unc and populations are the energy job's",
        "identity": "the energy job's canonical document with task.prop and the resolved task.gw written back",
        "validated": "PySCF 2.13 gw_exact and gw_ac on water/cc-pVDZ (HF and PBE starts); the BSE against TDHF/CIS limits",
        "refused": "open shells and unrestricted references, correlated methods, meta-GGA, range-separated and nonlocal functionals, dispersion, cells (a plane-wave cell is cell.gw), X2C/ECP, solvent, embedding, density fitting of the reference, the accuracy contract, basis ladders",
        "not_here": "evGW/qsGW, off-diagonal self-energy, contour deformation, the spectral function, BSE oscillator strengths, dynamical screening of the kernel",
        "omitted": OMITTED
    })
}
