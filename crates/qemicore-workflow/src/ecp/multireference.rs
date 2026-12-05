//! Multireference energies on the ECP valence reference: `ECP-CASCI`,
//! `ECP-CASSCF`, `ECP-NEVPT2` and `ECP-CASPT2`, on the def2-SVP/TZVP pairs
//! and on the LANL2DZ and LANL2DZ+6-31G pairs (since 2026-10-27).
//!
//! The reference is the route's own valence Hartree–Fock determinant
//! ([`super::correlation::Reference`]): ECP-RHF on a closed shell, ECP-ROHF
//! (Roothaan's diagonal blocks, the all-electron route's default) on an
//! open one, the starting orbitals the all-electron multireference route
//! takes. The methods are the all-electron ones, unchanged
//! ([`crate::multireference::evaluate_supplied`],
//! [`crate::multireference::evaluate_casci`]): the active space
//! (`task.active_space`, resolved by the all-electron rules: `window`, the
//! default, `natural`, `entropy` and `avas` over the pair's valence basis
//! functions), the reference-energy check, CASSCF ([`qemicore_corr::casscf`]),
//! strongly contracted NEVPT2 by default (partially contracted or
//! uncontracted on request) and CASPT2 ([`qemicore_corr::mrpt`]), the
//! method controls (`method.multireference`) and the result block
//! (`multireference`). What differs is the Hamiltonian they are handed —
//! the correlated route's ([`super::correlation::hamiltonian`]): the kinetic
//! matrix plus the reference's model attraction, the dense valence integrals
//! and the effective-ion repulsion. `ECP-CASCI` is the configuration
//! interaction CASSCF starts from, in the selected orbitals, without the
//! orbital optimisation; the all-electron route has no CASCI job.
//!
//! The lowest state of the sector the multiplicity fixes is solved for, as
//! on the all-electron route, unless `method.multireference.states` names a
//! state average on `ECP-CASSCF`, `ECP-NEVPT2` or `ECP-CASPT2`: the
//! orbitals are then optimised for the weighted average of the lowest states
//! of the job's multiplicity (`qemicore_corr::casscf::run_state_averaged`),
//! and the perturbation theories correct each state of it on its own
//! (`qemicore_corr::mrpt::run_states`), by the all-electron route's rules
//! (`crate::multireference`, "State averaging"); `ECP-CASCI` refuses it. Every singly occupied
//! ROHF orbital is active, and an open shell takes the window selection only.
//!
//! Gradients, optimizations and frequencies of one state (since 2026-11-07)
//! are numerical ([`super::numerical`]): central differences of the
//! method's total energy, the pair rebuilt, the reference re-converged and
//! the space re-selected at every displaced geometry.
//!
//! # The frozen core
//!
//! `method.frozen_core` counts the lowest explicit orbitals, which CASSCF
//! keeps as the reference has them (doubly occupied, never rotated) and the
//! perturbation theories keep doubly occupied in every perturber. For
//! `ECP-NEVPT2` and `ECP-CASPT2` in a window the default is the correlated
//! route's: the conventional core less the ECP core
//! ([`super::correlation::FROZEN_CORE_RULE`]: iodine 4, silver 0, LANL2DZ
//! Na/Cl/Fe 0), refused where that is undefined (Rb, Sr, Cs, Ba, La, Hf–Hg
//! with def2) unless `"none"` or a count is named. `ECP-CASSCF` keeps the
//! all-electron CASSCF default, no frozen core. A frozen core is a statement
//! about the lowest canonical orbitals, so the rotated selections (`natural`,
//! `entropy`, `avas`) run with none and refuse one, as on the all-electron
//! route; `ECP-CASCI`, whose energy no frozen core changes, refuses one.
//!
//! # What is not here
//!
//! Selected CI (`ECP-SCI`), the factorised routes (`engine.fock = "df"`,
//! `engine.cholesky_threshold`), FCIDUMP and property-operator exports,
//! analytic gradients and properties of a multireference state, cube and Molden
//! files, and an `engine.rohf_convention` other than the fixed Roothaan
//! blocks: each refused by name. No state average is offered on
//! `ECP-CASCI`, no multi-state CASPT2 (QD-NEVPT2 is `method.multireference.multistate = "qd"`), and no Kohn–Sham
//! reference. The electrons
//! each ECP replaces contribute no core or core–valence correlation, and the
//! method error terms are the library's heuristics, not calibrated on ECP
//! references. CASSCF, NEVPT2 and CASCI were validated against PySCF fed this
//! repository's basis and ECP numbers (`tests/fixtures/ecp-mr`); CASPT2,
//! which PySCF does not have, runs the validated Hamiltonian through the
//! all-electron CASPT2 unchanged.

use super::{correlation, invalid, solve};
use crate::multireference::{self as mr, Method, Orbitals, Request, Supplied};
use crate::settings::ActiveSpaceSettings;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        ecp::{EcpCorrelationPlan, EcpPlan},
        job::{FrozenCoreSpec, JobSpec},
        result::CalcResult,
    },
};
use qemicore_ints::MdEngine;
use qemicore_scf::rohf::{Convention, RohfResult};

/// The multireference methods of the ECP routes.
pub(crate) const METHODS: [&str; 4] = ["ECP-CASCI", "ECP-CASSCF", "ECP-NEVPT2", "ECP-CASPT2"];
/// Numerical-route identity of a def2 multireference job.
pub(crate) const CONVENTION: &str = "native-general-ecp-multireference/1";
/// Numerical-route identity of a LANL2DZ multireference job.
pub(crate) const PAIRED_CONVENTION: &str = "native-paired-ecp-multireference/1";
/// Engine label of a def2 multireference job.
pub(crate) const ENGINE: &str = "native-md/general-ecp-multireference";
/// Engine label of a LANL2DZ multireference job.
pub(crate) const PAIRED_ENGINE: &str = "native-md/paired-ecp-multireference";
/// What every multireference ECP job publishes in `unc.omitted`.
pub(crate) const OMISSION: &str = "ECP multireference energies correlate the explicit valence electrons of the ECP-HF reference only: the electrons each potential replaces contribute no core or core-valence correlation, and no core-polarization potential is included; frozen-core, active-space and basis-set errors are not estimated beyond the methods' own terms, which are the library's heuristics, not calibrated on ECP references.";
pub(super) const RATIONALE: &str = "Pinned def2 basis with the def2 (Stuttgart-Koeln) ECP on Rb-La and Hf-Rn, all-electron H-Kr; dense valence HF reference (RHF closed shell, ROHF open shell) on the general s-f projector model; the all-electron CASCI, CASSCF, NEVPT2 and CASPT2 in task.active_space over dense native ERIs with the model attraction in the one-electron operator; no core correlation, density fitting or physical accuracy certificate";
pub(super) const PAIRED_RATIONALE: &str = "Pinned LANL2DZ Na/Cl/Fe pair (with all-electron 6-31G H/He for LANL2DZ+6-31G); dense valence HF reference (RHF closed shell, ROHF open shell) on the paired route's refined model; the all-electron CASCI, CASSCF, NEVPT2 and CASPT2 in task.active_space over dense native ERIs with the model attraction in the one-electron operator; no core correlation, density fitting or physical accuracy certificate";
/// Reference labels.
const RESTRICTED: &str = "ECP-RHF";
const OPEN: &str = "ECP-ROHF";

/// Which multireference method a job names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Level {
    /// Configuration interaction in the selected orbitals.
    Casci,
    /// One of the all-electron route's orbital-optimising methods.
    Optimised(Method),
}

impl Level {
    /// The all-electron method whose space, ceilings and controls apply:
    /// CASSCF's for a CASCI.
    fn method(self) -> Method {
        match self {
            Self::Casci => Method::Casscf,
            Self::Optimised(method) => method,
        }
    }

    /// What `ecp.plan.correlation.method` says runs.
    fn label(self) -> &'static str {
        match self {
            Self::Casci => "CASCI",
            Self::Optimised(method) => method.label(),
        }
    }
}

fn level(spec: &JobSpec) -> Option<Level> {
    let is = |name: &str| spec.method.method.eq_ignore_ascii_case(name);
    if is(METHODS[0]) {
        Some(Level::Casci)
    } else if is(METHODS[1]) {
        Some(Level::Optimised(Method::Casscf))
    } else if is(METHODS[2]) {
        Some(Level::Optimised(Method::Nevpt2))
    } else if is(METHODS[3]) {
        Some(Level::Optimised(Method::Caspt2))
    } else {
        None
    }
}

/// Whether a job names one of [`METHODS`].
pub(crate) fn requested(spec: &JobSpec) -> bool {
    level(spec).is_some()
}

/// The canonical spelling of a multireference method.
pub(super) fn canonical_name(spec: &JobSpec) -> Option<&'static str> {
    METHODS
        .iter()
        .find(|m| spec.method.method.eq_ignore_ascii_case(m))
        .copied()
}

/// Whether `method.frozen_core` asks for a frozen core at all.
fn freezes(spec: &JobSpec) -> bool {
    match spec.method.frozen_core.as_ref() {
        None | Some(FrozenCoreSpec::Count(0)) => false,
        Some(FrozenCoreSpec::Named(name)) => !name.eq_ignore_ascii_case("none"),
        Some(FrozenCoreSpec::Count(_)) => true,
    }
}

/// Whether the job's space is the canonical window.
fn windowed(spec: &JobSpec) -> bool {
    spec.task
        .active_space
        .as_ref()
        .and_then(|space| space.selection.as_deref())
        .is_none_or(|selection| selection.eq_ignore_ascii_case("window"))
}

/// Refuse, by name, every part of a multireference request this route does
/// not do: called from the ECP canonicalisation before anything is built.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    let Some(level) = level(spec) else {
        return Ok(());
    };
    let name = spec.method.method.as_str();
    // The properties, the step and the derivative controls, in the numerical
    // route's words.
    super::numerical::validate(spec)?;
    let e = &spec.engine;
    if e.fock
        .as_deref()
        .is_some_and(|f| !f.eq_ignore_ascii_case("dense"))
        || e.auxiliary_correlation.is_some()
        || e.auxiliary.is_some()
    {
        return Err(invalid("engine.fock", correlation::DENSE_ONLY));
    }
    if e.cholesky_threshold.is_some() {
        return Err(invalid(
            "engine.cholesky_threshold",
            "the factorised (Cholesky) multireference route is not wired on the ECP routes; the ECP multireference methods run on the exact dense integrals",
        ));
    }
    if e.stability.is_some() {
        return Err(invalid(
            "engine.stability",
            "the stability analysis is offered on the ECP-RHF/UHF/ROHF single points, not on a multireference job; run it on the reference method",
        ));
    }
    if e.rohf_convention.is_some() {
        return Err(invalid(
            "engine.rohf_convention",
            "an open-shell ECP multireference job starts from ECP-ROHF orbitals with Roothaan's diagonal blocks (the all-electron route's); the convention is fixed, so drop engine.rohf_convention",
        ));
    }
    if spec.task.molden || !spec.task.cubes.is_empty() {
        return Err(invalid(
            "task.cubes",
            "cube and Molden files of a multireference ECP job are not written (they would be the reference's, not the multireference state's); request them on ECP-RHF/ROHF",
        ));
    }
    if spec.task.fcidump || spec.task.operators.is_some() {
        return Err(invalid(
            "task.fcidump",
            "FCIDUMP and property-operator exports are written for the all-electron multireference jobs only: the operators would count the core electrons the potential replaces",
        ));
    }
    if spec.method.fno_threshold.is_some() {
        return Err(invalid(
            "method.fno_threshold",
            "frozen natural orbitals are not wired on the ECP routes; the orbital space of a multireference job is task.active_space and method.frozen_core",
        ));
    }
    if spec.method.pno.is_some() {
        return Err(invalid(
            "method.pno",
            "PNO controls do not apply to a multireference method",
        ));
    }
    if level == Level::Casci {
        if spec.method.multireference.is_some() {
            return Err(invalid(
                "method.multireference",
                "ECP-CASCI diagonalises once in fixed orbitals and reads none of the multireference controls (they are CASSCF's, NEVPT2's and CASPT2's); drop the block",
            ));
        }
        if freezes(spec) {
            return Err(invalid(
                "method.frozen_core",
                "a CASCI keeps every core orbital doubly occupied, so a frozen core changes nothing and is not accepted and discarded; drop method.frozen_core",
            ));
        }
    }
    mr::admit_active_space(spec, level.method(), name)?;
    if let Level::Optimised(method) = level {
        mr::controls(method, spec)?;
    }
    Ok(())
}

/// Write the canonical method, active space, controls and frozen core of a
/// multireference job into `result` (the canonical document being built).
pub(super) fn canonical(spec: &JobSpec, result: &mut JobSpec) -> Result<()> {
    let Some(level) = level(spec) else {
        return Ok(());
    };
    crate::settings::canonicalize_active_space(spec, result)?;
    result.method.multireference = match level {
        Level::Casci => None,
        Level::Optimised(method) => Some(mr::canonical_block(method, &mr::controls(method, spec)?)),
    };
    result.method.frozen_core = Some(FrozenCoreSpec::Count(canonical_frozen_core(spec, level)?));
    Ok(())
}

/// The frozen-core count a multireference job runs with ([module
/// docs](self)): two spellings of one count are one job.
fn canonical_frozen_core(spec: &JobSpec, level: Level) -> Result<u32> {
    let requested = spec.method.frozen_core.as_ref();
    Ok(match requested {
        Some(FrozenCoreSpec::Count(n)) => *n,
        Some(FrozenCoreSpec::Named(name)) if name.eq_ignore_ascii_case("none") => 0,
        Some(FrozenCoreSpec::Named(name)) if name.eq_ignore_ascii_case("conventional") => {
            correlation::conventional_count(spec)?
        }
        Some(FrozenCoreSpec::Named(name)) => {
            return Err(invalid(
                "method.frozen_core",
                &format!("expected \"none\", \"conventional\" or a count; got {name:?}"),
            ));
        }
        None => match level {
            Level::Optimised(Method::Nevpt2 | Method::Caspt2) if windowed(spec) => {
                correlation::conventional_count(spec)?
            }
            _ => 0,
        },
    })
}

fn frozen_core(spec: &JobSpec) -> Result<usize> {
    match spec.method.frozen_core {
        Some(FrozenCoreSpec::Count(n)) => Ok(n as usize),
        _ => Err(invalid(
            "method.frozen_core",
            "a multireference job reached its plan without a resolved frozen-core count",
        )),
    }
}

/// The resolved space and controls of a canonical job.
fn resolved(spec: &JobSpec, level: Level) -> Result<(ActiveSpaceSettings, mr::Controls)> {
    let active = crate::settings::resolve_active_space(spec)?.ok_or_else(|| {
        invalid(
            "task.active_space",
            "a multireference ECP job reached its plan without an active space",
        )
    })?;
    Ok((active, mr::controls(level.method(), spec)?))
}

/// The plan's correlation block, with the size refusals of the methods
/// (before any integral): `None` for every other job.
pub(super) fn plan(spec: &JobSpec, pair: &PairedBasis) -> Result<Option<EcpCorrelationPlan>> {
    let Some(level) = level(spec) else {
        return Ok(None);
    };
    let frozen = frozen_core(spec)?;
    let (active, controls) = resolved(spec, level)?;
    let functions = pair.basis().n_functions();
    let shape = mr::planned_shape(Some(&active), functions, pair.occupation(), frozen)?;
    mr::admit_size(
        level.method(),
        &controls,
        shape.as_ref(),
        functions,
        frozen,
        None,
    )?;
    let conventional = correlation::conventional(pair).ok();
    Ok(Some(EcpCorrelationPlan {
        method: level.label().into(),
        reference: if pair.occupation().is_closed_shell() {
            RESTRICTED
        } else {
            OPEN
        }
        .into(),
        frozen_core: frozen,
        frozen_core_rule: if conventional == Some(frozen) {
            "conventional"
        } else {
            "explicit"
        }
        .into(),
        conventional_frozen_core: conventional,
    }))
}

/// The stage's allowance beyond the reference, priced into the plan: the
/// kinetic, overlap and core matrices, the rebuilt dense integrals, the
/// starting active Hamiltonian's transformation (two `nbf⁴` arrays, an upper
/// bound) and the methods' own workspace. Zero for every other job.
pub(super) fn workspace_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let Some(level) = level(spec) else {
        return Ok(0);
    };
    let basis = pair.basis();
    let n = basis.n_functions();
    let frozen = frozen_core(spec)?;
    let (active, controls) = resolved(spec, level)?;
    let shape = mr::planned_shape(Some(&active), n, pair.occupation(), frozen)?;
    let method = mr::workspace_bytes(level.method(), &controls, shape.as_ref(), n, frozen, None)?;
    let n4 = (n as u128).pow(4) * 8;
    let total = (1 << 20)
        + (n as u128).pow(2) * 8 * 4
        + 2 * n4
        + u128::from(method)
        + u128::from(MdEngine::eri_dense_workspace_bytes(ctx, basis)?)
        + 2 * u128::from(MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?);
    u64::try_from(total)
        .ok()
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("resource", "multireference workspace overflow"))
}

/// The open-shell reference as the all-electron multireference stage reads
/// it: the one set of spatial orbitals, the occupation and the energies. No
/// stability analysis ran and no fit was made.
fn open_reference(state: &qemicore_scf::model::Rohf<'_>) -> RohfResult {
    RohfResult {
        energy_total: state.energy_total(),
        energy_electronic: state.energy_electronic(),
        energy_nuclear: state.energy_ion(),
        orbital_energies: state.effective_orbital_energies().to_vec(),
        coefficients: state.coefficients().clone(),
        density_alpha: state.density_alpha().clone(),
        density_beta: state.density_beta().clone(),
        iterations: state.iterations(),
        residual: state.residual(),
        occupation: state.occupation(),
        stability: None,
        budget: state.budget().clone(),
        fitting: None,
    }
}

/// Converge the valence reference, record it as the HF job would, then run
/// the multireference method in the selected space and publish the
/// all-electron route's `multireference` block. Returns nothing to export.
pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    result: &mut CalcResult,
) -> Result<()> {
    let mut warnings = Vec::new();
    let outcome = evaluate(
        ctx,
        spec,
        pair,
        plan,
        reference,
        [0.0; 3],
        Some(&mut *result),
        &mut warnings,
    )?;
    // The total is the method's own number; the correlation energy is that
    // less the reference's, as on the all-electron route.
    result.energy.total = outcome.total;
    result.energy.correlation = Some(outcome.total - result.energy.scf);
    for term in outcome.budget.terms.iter().cloned() {
        result.unc.push(term);
    }
    result
        .unc
        .omitted
        .extend(outcome.budget.omitted.iter().cloned());
    result.unc.omitted.push(OMISSION.into());
    result.warnings.extend(warnings);
    result.multireference = Some(outcome.info);
    ctx.check_cancelled()
}

/// The multireference total energy of a job at `pair`'s geometry, the
/// reference re-converged and the space re-selected there and nothing
/// recorded: what a numerical derivative ([`super::numerical`]) differences.
pub(super) fn energy_at(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
) -> Result<f64> {
    energy_in_field(ctx, spec, pair, plan, reference, [0.0; 3])
}

/// The multireference total energy at `pair`'s geometry in the uniform field
/// `field`, nothing recorded: what a finite-field property
/// ([`super::numerical`]) differences.
pub(super) fn energy_in_field(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    field: [f64; 3],
) -> Result<f64> {
    Ok(evaluate(
        ctx,
        spec,
        pair,
        plan,
        reference,
        field,
        None,
        &mut Vec::new(),
    )?
    .total)
}

/// Converge the valence reference at `pair`'s geometry — recorded into
/// `record` as the HF job would, when given — and run the method on it.
#[allow(clippy::too_many_arguments)] // The job, its reference, field and record, unpacked.
fn evaluate(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    field: [f64; 3],
    record: Option<&mut CalcResult>,
    warnings: &mut Vec<qemicore_common::error::Warning>,
) -> Result<mr::Outcome> {
    let level = level(spec).ok_or_else(|| QError::Internal {
        location: "ecp::multireference".into(),
        message: "a job without a multireference method was routed here".into(),
    })?;
    let frozen = plan
        .correlation
        .as_ref()
        .map(|c| c.frozen_core)
        .ok_or_else(|| QError::Internal {
            location: "ecp::multireference".into(),
            message: "a multireference job's plan carries no correlation block".into(),
        })?;
    let (active, controls) = resolved(spec, level)?;
    let request = Request {
        method: level.method(),
        controls: &controls,
        frozen_core: frozen,
        active: Some(&active),
        multiplicity: spec.mol.mult,
        fcidump: false,
        operators: None,
        orbitals: false,
        scf: None,
    };
    let (mol, basis) = (pair.molecule(), pair.basis());
    let evaluate = |orbitals: Orbitals<'_>,
                    operators: &correlation::Hamiltonian<'_>,
                    warnings: &mut Vec<_>| {
        let supplied = Supplied {
            core_hamiltonian: &operators.core,
            overlap: &operators.overlap,
            eri: &operators.eri,
        };
        match level {
            Level::Casci => mr::evaluate_casci(
                ctx, MdEngine, mol, basis, orbitals, &supplied, &request, warnings,
            ),
            Level::Optimised(_) => mr::evaluate_supplied(
                ctx, MdEngine, mol, basis, orbitals, &supplied, &request, warnings,
            ),
        }
    };
    if pair.occupation().is_closed_shell() {
        let state = reference.rhf_in(ctx, pair, field)?;
        if let Some(result) = record {
            solve::record_rhf(plan, result, &state)?;
        }
        let operators = correlation::hamiltonian(ctx, pair, &state.model.hamiltonian.attraction)?;
        evaluate(Orbitals::Closed(&state.scf), &operators, warnings)
    } else {
        let state = reference.rohf_in(ctx, pair, Convention::Roothaan, field)?;
        if let Some(result) = record {
            solve::record_rohf(plan, result, &state)?;
        }
        let operators = correlation::hamiltonian(ctx, pair, &state.model().hamiltonian.attraction)?;
        let open = open_reference(&state);
        evaluate(Orbitals::Open(&open), &operators, warnings)
    }
}

/// What `capabilities` publishes for the routes' multireference energies.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": METHODS,
        "pairs": ["def2-SVP", "def2-TZVP", "LANL2DZ", "LANL2DZ+6-31G"],
        "references": {"closed_shell": RESTRICTED, "open_shell": "ECP-ROHF (Roothaan diagonal blocks, fixed)"},
        "runs": {"ECP-CASCI": "CASCI in the selected orbitals (lowest state of the sector)", "ECP-CASSCF": "CASSCF, or with method.multireference.states the state-averaged CASSCF over the lowest states of the job's multiplicity (weights relative, default equal)", "ECP-NEVPT2": "NEVPT2 on the CASSCF state (strongly contracted by default; method.multireference.contraction = pc or uc), or with states on each state of the state average", "ECP-CASPT2": "CASPT2 on the CASSCF state, or with states on each state of the state average"},
        "properties": ["energy", "gradient", "optimize", "frequencies", "dipole", "polarizability"],
        "derived_properties": "gradient, optimize and frequencies of one state are numerical (central differences of the method's total energy, the pair rebuilt, the reference re-converged and the space re-selected at every displaced geometry); dipole and polarizability are finite-field derivatives of that energy; see ecp.def2.numerical_derivatives. A state average names the state with method.multireference.target",
        "conventions": {"def2": CONVENTION, "lanl2dz": PAIRED_CONVENTION},
        "engines": {"def2": ENGINE, "lanl2dz": PAIRED_ENGINE},
        "active_space": "task.active_space as on the all-electron route: window (default), natural, entropy or avas over the pair's valence basis functions; an open shell takes the window only",
        "controls": "method.multireference as on the all-electron route (CASSCF tolerances, iterations, states and weights; NEVPT2 contraction and evaluation; CASPT2 shift and evaluation); none for ECP-CASCI",
        "integrals": "exact dense native ERIs over the pair's valence basis; the one-electron operator is the kinetic matrix plus the reference's model attraction; effective-ion repulsion",
        "frozen_core": {
            "control": "method.frozen_core: \"none\", \"conventional\" or a count of the lowest valence spatial orbitals, kept unrotated by CASSCF and doubly occupied in every perturber",
            "default": "ECP-NEVPT2 and ECP-CASPT2 in a window: the correlated route's conventional core less the ECP core (ecp.def2.correlation.frozen_core); ECP-CASSCF, and every rotated selection: none; ECP-CASCI refuses one",
            "recorded": "the canonical job carries the count; ecp.plan.correlation carries the method, the reference, the count, its rule and the conventional count where defined"
        },
        "results": ["energy.correlation (the method's total less the reference)", "multireference (the all-electron block: space, CASSCF record, baseline and perturbation detail)", "ecp.plan.correlation"],
        "unsupported": ["ECP-SCI (selected CI)", "state averaging on ECP-CASCI", "multi-state CASPT2 (QD-NEVPT2 is multistate = qd)", "excited roots of a single-state job", "density fitting and Cholesky factorisation", "FCIDUMP and property-operator exports", "analytic gradients and response properties of a multireference state", "saddle searches and reaction paths", "numerical derivatives of an untargeted state average or with an avas or entropy selection", "engine.rohf_convention", "cube and Molden files"],
        "uncertainty_omission": OMISSION,
        "validation": "tests/fixtures/ecp-mr: PySCF 2.13 CASCI, CASSCF and SC-NEVPT2 on qemicore's basis/ECP numbers (frozen-core NEVPT2 against PySCF in the frozen-core-folded Hamiltonian); CASPT2 is the all-electron code on the validated Hamiltonian, with no external ECP reference",
        "physical_accuracy_certified": false
    })
}
