//! The way through each refusal and warning, as data.
//!
//! Every code that names a way through in its sentence names it here as a
//! [`Remediation`]: a JSON Patch against the job that triggered it, or a named
//! alternative, with the effect stated. The numbers in a patch are computed,
//! not quoted from the message — the loosest target the ladder meets, the
//! budget the chosen level needs, the level to pin — so that applying the
//! patch closes: it yields success or a different code, never the same one.
//! `tests/remediation.rs` applies every patch emitted here and holds it to
//! that.
//!
//! Keyed by the structured fields a refusal carries (`field`, `what`, the
//! variant), and for the two `InvalidInput` fields that serve two refusals
//! each, by a phrase of the message — the price of a taxonomy that keeps its
//! codes few.

use qemicore_common::QError;
use qemicore_common::error::Warning;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::CalcResult;
use qemicore_common::units::Energy;
use qemicore_uq::Calibration;
use serde_json::json;

use crate::contract::{
    self, JobClass, LADDER, Rung, SpinClass, effective_error_for, effective_error_in,
};

/// The codes that carry a typed remediation in this build, for the
/// capabilities document.
pub const REMEDIATED_CODES: &[&str] = &[
    "TARGET_UNREACHABLE",
    "INVALID_INPUT",
    "UNSUPPORTED",
    "MEM_EXCEEDED",
    "SCF_NO_CONV",
    "SCF_UNSTABLE",
    "NUMERIC",
    "TARGET_MISSED",
    "SPIN_CONTAMINATION",
    "FUNCTIONAL_OVERRIDDEN",
    "THC_RANK_TARGET_NOT_REACHED",
    "SPECTRAL_RESIDUAL_NOT_REACHED",
    "CASPT2_INTRUDER",
    "NEVPT2_SMALL_DENOMINATOR",
    "SCI_STATES_BELOW",
    "MULTIREFERENCE_SPIN_STATE",
    "TDA_NONPOSITIVE_ROOT",
    "EXCITATION_REFERENCE_NOT_AUFBAU",
    "EOM_DOUBLE_EXCITATION",
    "TUNNEL_WIGNER_RANGE",
    crate::answers::TARGET_WARNING,
    crate::fragmentation::WARNING,
    crate::vibronic::analysis::UNCAPTURED,
];

/// A target to suggest where none was readable; see [`example_target`].
const EXAMPLE_TARGET: &str = "25 kcal/mol";

/// A reachable target for `spec`'s spin class: [`EXAMPLE_TARGET`] where the
/// top of the ladder meets it for that class, and otherwise the loosest
/// figure the top promises the class. The reference rung's held-out error is
/// wider for open-shell jobs than 25 kcal/mol, and a patch that promises
/// success must not lead to a refusal.
fn example_target(spec: &JobSpec) -> String {
    let top = effective_error_for(contract::reference_rung(), SpinClass::of(spec));
    if top.is_finite() && kcal(top) > 25.0 {
        target_text(top)
    } else {
        EXAMPLE_TARGET.to_owned()
    }
}

/// Everything a finished result's error and warnings have a way through.
#[must_use]
pub fn suggest(result: &CalcResult, spec: &JobSpec) -> Vec<Remediation> {
    let mut out = Vec::new();
    if let Some(error) = &result.error {
        out.extend(for_error(error, spec));
    }
    for warning in &result.warnings {
        out.extend(for_warning(warning, result, spec));
    }
    out
}

/// The way through a refusal of `spec`.
#[must_use]
pub fn for_error(error: &QError, spec: &JobSpec) -> Vec<Remediation> {
    // A provider named on a route that does not consult it, or that no
    // entry point installed: the member to drop.
    if let Some(remediations) = crate::providers::remediation(error, spec) {
        return remediations;
    }
    // A job on a periodic cell has its own ways through: none of the
    // molecular SCF's controls exists there.
    if let Some(remediations) = crate::periodic::plane_wave::remediation(error, spec) {
        return remediations;
    }
    // A quantum-embedding job's door refusals, each with the member to drop.
    if let Some(remediations) = crate::fragmentation::remediation(error, spec) {
        return remediations;
    }
    // A spectroscopy job's, and a distributed build's.
    if let Some(remediations) = crate::spectroscopy::remediation(error, spec) {
        return remediations;
    }
    // An MP2-F12, G0W0 or MD job's.
    if let Some(remediations) = crate::post_reference::remediation(error, spec) {
        return remediations;
    }
    if let Some(remediations) = crate::distributed::remediation(error, spec) {
        return remediations;
    }
    // An answer job has no molecule and no level of theory: none of the
    // ways through below applies to it, and its own are its module's.
    if crate::answers::requested(spec).is_some() {
        return crate::answers::remediation(error.code(), &error.to_string(), spec);
    }
    // Nor has a model job, whose refusals name the member to change.
    if crate::lattice_model::requested(spec).is_some() {
        return Vec::new();
    }
    match error {
        QError::Numeric { operation, .. } if operation == "cache/verify" => {
            vec![Remediation::alternative(
                "NUMERIC",
                "preserve the cache evidence and investigate the mismatch",
                "compare engine/build provenance and differing fields; recompute without --store or explicitly choose a separate store after review; verification never repairs the original entry",
            )]
        }
        QError::TargetUnreachable { .. } => target_unreachable(spec),
        QError::InvalidInput { field, message } => invalid_input(field, message, spec),
        QError::Unsupported { what, .. } => unsupported(what, spec),
        QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        } => memory_exceeded(spec, *requested_bytes, *available_bytes),
        QError::ScfNoConvergence { .. } => scf_no_convergence(),
        QError::Numeric { message, .. }
            if crate::multireference::requested(spec)
                == Some(crate::multireference::Method::Caspt2)
                && (message.contains("the first-order equations did not converge")
                    || message.contains("the smallest denominator did not")) =>
        {
            caspt2_unconverged()
        }
        QError::ScfUnstable { kind, .. } if crate::excitations::requested(spec) => {
            excitation_unstable(kind, spec)
        }
        QError::ScfUnstable { kind, .. } => scf_unstable("SCF_UNSTABLE", kind, spec),
        _ => Vec::new(),
    }
}

/// The way through a warning on `result`.
#[must_use]
pub fn for_warning(warning: &Warning, result: &CalcResult, spec: &JobSpec) -> Vec<Remediation> {
    match warning.code.as_str() {
        code if crate::answers::requested(spec).is_some() => {
            crate::answers::remediation(code, &warning.message, spec)
        }
        // The X2C and paired-ECP routes report an instability and refuse to
        // follow it, and have no broken-symmetry guess: neither ordinary
        // remedy exists there, so none is named.
        "SCF_UNSTABLE" if crate::x2c::requested(spec) || crate::ecp::requested(spec) => Vec::new(),
        "SCF_UNSTABLE" if crate::excitations::requested(spec) => {
            excitation_unstable(&warning.message, spec)
        }
        "SCF_UNSTABLE" => scf_unstable("SCF_UNSTABLE", &warning.message, spec),
        crate::fragmentation::WARNING => crate::fragmentation::warning_remediation(),
        "SPIN_CONTAMINATION" => vec![Remediation::patch(
            "SPIN_CONTAMINATION",
            vec![PatchOp::replace("/method/method", "ROHF")],
            "a spin-pure restricted open-shell reference: no contamination, an energy \
             above UHF's by the relaxation it forgoes",
        )],
        "FUNCTIONAL_OVERRIDDEN" => vec![Remediation::patch(
            "FUNCTIONAL_OVERRIDDEN",
            vec![PatchOp::remove("/method/functional")],
            "the composed xc block alone, which is what ran; the named functional was \
             ignored",
        )],
        "TARGET_MISSED" => target_missed(result, spec),
        "THC_RANK_TARGET_NOT_REACHED" => vec![Remediation::alternative(
            "THC_RANK_TARGET_NOT_REACHED",
            "review the THC rank ceiling and local-fit controls",
            "inspect the recorded candidate bounds, increase task.encoding.thc.rank within n(n+1)/2 and the memory ceiling, or improve the local fit; an unmet allowance must not be relabeled as achieved, and neither change guarantees a globally optimal fit",
        )],
        "SPECTRAL_RESIDUAL_NOT_REACHED" => vec![Remediation::alternative(
            "SPECTRAL_RESIDUAL_NOT_REACHED",
            "review the spectral sector and iteration controls",
            "increase task.spectral.max_iterations or max_subspace within the native limits and memory ceiling, or reduce the active space; neither guarantees the global lowest root",
        )],
        code => {
            let excited = excitation_warning(code);
            if excited.is_empty() {
                multireference_warning(code)
            } else {
                excited
            }
        }
    }
}

/// The way through an unstable reference on an excitation job.
///
/// The ordinary remedies do not all apply: an unrestricted reference has no
/// excited-state method here, so it is not offered. What is: the
/// Tamm–Dancoff states, which are defined where the full response problem
/// has no real root, when the job asked for the full problem; and following
/// the instability, when it is one a restricted determinant can follow.
fn excitation_unstable(kind: &str, spec: &JobSpec) -> Vec<Remediation> {
    const TRIGGER: &str = "SCF_UNSTABLE";
    let mut out = Vec::new();
    let full = spec
        .task
        .excitations
        .as_ref()
        .and_then(|block| block.approximation.as_deref())
        .is_some_and(|name| name.eq_ignore_ascii_case("full"));
    if full {
        out.push(
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/task/excitations/approximation", "tda")],
                "the Tamm-Dancoff states on the same reference (CIS on Hartree-Fock, TDA with \
                 a functional), which exist where the full response problem has no real root. \
                 A root that is not positive is then reported as a warning: the reference is \
                 not the ground state of its method, and the states are measured from it all \
                 the same",
            )
            .closing_with(
                "success, with the warning TDA_NONPOSITIVE_ROOT if a root is not positive",
            ),
        );
    }
    let leaves_the_restricted_space = ["triplet", "UHF", "unrestricted", "complex"]
        .iter()
        .any(|word| kind.contains(word));
    if leaves_the_restricted_space {
        out.push(Remediation::alternative(
            TRIGGER,
            "method.method = CCSD (EOM-CCSD), or a geometry at which the closed shell is stable",
            "the instability leads out of the real restricted determinants, where this build \
             has no excited-state method: an unrestricted or complex reference is refused on \
             an excitation job. EOM-CCSD measures its states from the correlated ground state \
             and does not require the Hartree-Fock determinant to be stable",
        ));
    } else {
        out.push(
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::add("/engine/stability/mode", "follow")],
                "follows the instability down to the lower restricted solution and solves \
                 the response problem there; the result records what was followed",
            )
            .closing_with("success, or SCF_UNSTABLE if the lower solution is unstable in turn"),
        );
    }
    out
}

/// The way through an excited-state method's warning. Each is an
/// alternative, not a patch: the remedy is a choice of reference or of
/// method that the engine has no number to make.
fn excitation_warning(code: &str) -> Vec<Remediation> {
    use crate::excitations::{DOUBLE_EXCITATION_WARNING, NOT_AUFBAU_WARNING, TDA_ROOT_WARNING};
    let (name, effect) = match code {
        TDA_ROOT_WARNING => (
            "method.method = CCSD (EOM-CCSD), or engine.stability.mode = follow",
            "a Tamm-Dancoff root at or below zero means the reference is not the ground state \
             of its own method in that spin symmetry, and every state is measured from the \
             wrong origin. Following a singlet instability reaches the lower restricted \
             solution; a triplet one leads to an unrestricted determinant, which has no \
             excited-state method here, and EOM-CCSD on the correlated ground state is the \
             way through",
        ),
        NOT_AUFBAU_WARNING => (
            "engine.stability.mode = follow, or another engine.guess",
            "an occupied orbital above a virtual one means the SCF converged to a determinant \
             that is not the Aufbau one; its excitation spectrum has non-positive roots. \
             Converge the Aufbau solution and run again",
        ),
        DOUBLE_EXCITATION_WARNING => (
            "a multireference treatment of the state (CASSCF, NEVPT2 or CASPT2 on its \
             multiplicity), where it is the lowest of its sector",
            "EOM-CCSD describes a state that is mostly a two-electron excitation without the \
             triples it needs; the state's own budget carries a floor, not an estimate. No \
             triples-corrected EOM method exists in this build, and the multireference \
             methods solve for the lowest state of a sector only",
        ),
        _ => return Vec::new(),
    };
    vec![Remediation::alternative(code, name, effect)]
}

/// The way through a refusal of a method name alone: a DLPNO spelling, a
/// pair-natural-orbital method on the dense route, and `EOM-CCSD` on a job
/// that asks for no excited states.
fn method_name_unsupported(what: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    const OWN: &str = "success, or the code the job has on its own";
    // The pair-natural-orbital methods run from factors only: a job that
    // names no factorisation is given the Cholesky route with the name.
    let factorised =
        spec.engine.fock.as_deref() == Some("df") || spec.engine.cholesky_threshold.is_some();
    let cholesky = || {
        PatchOp::add(
            "/engine/cholesky_threshold",
            qemicore_ints::cholesky::DEFAULT_THRESHOLD,
        )
    };
    if let Some((_, instead)) = crate::coupled_cluster::refused_name(&spec.method.method)
        && what.starts_with("method.method = ")
    {
        let mut ops = vec![PatchOp::replace("/method/method", instead)];
        if !factorised {
            ops.push(cholesky());
        }
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                ops,
                "the pair-natural-orbital method this build has, under its own name: the \
                 local model in projected-atomic-orbital domains from three-index factors \
                 (Cholesky vectors where the job names no factorisation), with its \
                 truncation account on the result",
            )
            .closing_with(OWN),
        ]);
    }
    if what.starts_with("pair-natural-orbital coupled cluster (")
        && what.contains("on the dense-integral route")
        && let Some(level) = crate::coupled_cluster::requested(spec)
    {
        let canonical = if level.has_triples() {
            "CCSD(T)"
        } else {
            "CCSD"
        };
        let mut to_canonical = vec![PatchOp::replace("/method/method", canonical)];
        if spec.method.pno.is_some() {
            to_canonical.push(PatchOp::remove("/method/pno"));
        }
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![cholesky()],
                "the same method from Cholesky vectors of the same integrals: the route the \
                 pair-natural-orbital model runs on (engine.fock = \"df\" is the other)",
            )
            .closing_with(OWN),
            Remediation::patch(
                TRIGGER,
                to_canonical,
                "the canonical method on the dense integrals, with no local truncation",
            )
            .closing_with(OWN),
        ]);
    }
    if what.starts_with("method.method = ") && what.contains(" with task.prop = ") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/task/prop", "excitations")],
                "the EOM-CCSD excited states of the CCSD ground state, which is what the \
                 method name asks for",
            )
            .closing_with(OWN),
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method/method", "CCSD")],
                "the same property on the CCSD ground state, under the name its energy has",
            )
            .closing_with(OWN),
        ]);
    }
    None
}

/// The way through a refusal that turns on excited states or on the names
/// of the local coupled-cluster methods, or `None` for any other refusal.
///
/// Keyed by how `excitations::validate_request` and the name refusals of
/// `coupled_cluster::validate_request` begin or phrase their `what`.
fn excitation_unsupported(what: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    const OWN: &str = "success, or the code the job has on its own";
    const SUBJECT: &str = "excited states (task.prop = \"excitations\")";
    if let Some(remediations) = method_name_unsupported(what, spec) {
        return Some(remediations);
    }
    let rest = what.strip_prefix(SUBJECT)?;
    if let Some(remediations) = factorised_eom_unsupported(rest, spec) {
        return Some(remediations);
    }
    if rest.contains("with engine.fock = ") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/engine/fock")],
                "the workflow's default build for an excitation job: the dense array, or the \
                 integral-direct build above the size where the array stops being sensible",
            )
            .closing_with(OWN),
        ]);
    }
    if rest.starts_with(" by linear response with a frozen core") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/method/frozen_core")],
                "the same states from every occupied orbital, which is what CIS, TDHF, TDA \
                 and TDDFT compute",
            )
            .closing_with(OWN),
        ]);
    }
    if rest.starts_with(" with a solvent model")
        || rest.starts_with(" in the SMD solvation model")
        || rest.starts_with(" of EOM-CCSD in a solvent model")
        || rest.starts_with(" in external point charges")
    {
        let ops = without_environment(spec);
        return Some(if ops.is_empty() {
            Vec::new()
        } else {
            vec![
                Remediation::patch(
                    TRIGGER,
                    ops,
                    "the excited states of the molecule in the gas phase",
                )
                .closing_with(OWN),
            ]
        });
    }
    if let Some(field) = rest.strip_prefix(" with task.")
        && !field.contains(' ')
    {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove(&format!("/task/{field}"))],
                "the excited states alone; request the analysis on an energy job at the same \
                 level",
            )
            .closing_with(OWN),
        ]);
    }
    if rest.starts_with(" with method.method = ") && spec.mol.mult == 1 {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method/method", "CCSD")],
                "EOM-CCSD: the correlated excited-state method this build has",
            )
            .closing_with(OWN),
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method/method", "RHF")],
                "linear response of the closed-shell reference: CIS or TDHF, and TDA or TDDFT \
                 with method.functional",
            )
            .closing_with(OWN),
        ]);
    }
    Some(vec![Remediation::alternative(
        TRIGGER,
        "task.prop = excitations on a closed-shell HF, RHF (with or without a functional) or \
         CCSD job of an isolated molecule",
        "what the excited-state methods of this build run on; `qemicore capabilities` lists \
         every combination refused",
    )])
}

/// Whether an EOM-CCSD job asks for singlet energies alone: the default
/// spin, or `singlet`, and no spectrum — what the factorised route computes.
fn singlet_energies_only(spec: &JobSpec) -> bool {
    spec.task.excitations.as_ref().is_none_or(|block| {
        block.spectrum.is_none()
            && block
                .spin
                .as_deref()
                .is_none_or(|spin| spin.eq_ignore_ascii_case("singlet"))
    })
}

/// The patch that leaves a job's factorisation for the dense array: every
/// member of the engine block that names factors or a build that reads none,
/// and only those the job set.
fn dense_route(spec: &JobSpec) -> Vec<PatchOp> {
    let engine = &spec.engine;
    let mut ops = Vec::new();
    if engine.cholesky_threshold.is_some() {
        ops.push(PatchOp::remove("/engine/cholesky_threshold"));
    }
    if matches!(engine.fock.as_deref(), Some("df" | "direct")) {
        ops.push(PatchOp::remove("/engine/fock"));
    }
    if engine.auxiliary.is_some() {
        ops.push(PatchOp::remove("/engine/auxiliary"));
    }
    if engine.auxiliary_correlation.is_some() {
        ops.push(PatchOp::remove("/engine/auxiliary_correlation"));
    }
    ops
}

/// The way through a refusal that turns on EOM-CCSD's factorised route —
/// triplets or a spectrum asked of it, an integral-direct build with no
/// factorisation, the dense equations' orbital ceiling — or `None` for any
/// other. `rest` is the refusal's `what` after the excited-state subject.
fn factorised_eom_unsupported(rest: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    const OWN: &str = "success, or the code the job has on its own";
    let dense_ceiling = format!(
        "success, or UNSUPPORTED naming the dense ceiling of {} correlated orbitals",
        qemicore_corr::cc::eom::MAX_CORRELATED_ORBITALS
    );
    let factorised = || {
        Remediation::patch(
            TRIGGER,
            vec![PatchOp::add(
                "/engine/cholesky_threshold",
                qemicore_ints::cholesky::DEFAULT_THRESHOLD,
            )],
            "the Cholesky route: factorised CCSD and singlet EOM-CCSD from Cholesky vectors, \
             with no four-index array and the excitation energies' factorisation term in \
             each state's budget",
        )
    };
    if rest.starts_with(" by EOM-CCSD with triplet states")
        || rest.starts_with(" by EOM-CCSD with a spectrum")
    {
        let mut singlets = Vec::new();
        if let Some(block) = spec.task.excitations.as_ref() {
            if block
                .spin
                .as_deref()
                .is_some_and(|spin| !spin.eq_ignore_ascii_case("singlet"))
            {
                singlets.push(PatchOp::replace("/task/excitations/spin", "singlet"));
            }
            if block.spectrum.is_some() {
                singlets.push(PatchOp::remove("/task/excitations/spectrum"));
            }
        }
        let mut out = Vec::new();
        if !singlets.is_empty() {
            out.push(
                Remediation::patch(
                    TRIGGER,
                    singlets,
                    "the singlet excitation energies on the factorised route, with no \
                     oscillator strength or transition moment",
                )
                .closing_with(OWN),
            );
        }
        out.push(
            Remediation::patch(
                TRIGGER,
                dense_route(spec),
                "the dense route, which computes triplets, oscillator strengths and \
                 transition moments",
            )
            .closing_with(&dense_ceiling),
        );
        return Some(out);
    }
    if rest.starts_with(" by EOM-CCSD with engine.fock = \"direct\"") {
        let mut out = vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/engine/fock")],
                "the dense route: the four-index array the EOM-CCSD equations read",
            )
            .closing_with(&dense_ceiling),
        ];
        if singlet_energies_only(spec) {
            out.push(factorised().closing_with(OWN));
        }
        return Some(out);
    }
    if rest.starts_with(" by EOM-CCSD over ") && singlet_energies_only(spec) {
        return Some(vec![factorised().closing_with(
            "success, or UNSUPPORTED naming the factorised workspace ceiling",
        )]);
    }
    None
}

/// The way through a multireference method's warning. Each is an
/// alternative, not a patch: the remedy is a choice of level shift, of
/// active space or of multiplicity that the engine has no number to make.
fn multireference_warning(code: &str) -> Vec<Remediation> {
    use crate::multireference::{
        INTRUDER_WARNING, SMALL_DENOMINATOR_WARNING, SPIN_WARNING, STATES_BELOW_WARNING,
    };
    let (name, effect) = match code {
        INTRUDER_WARNING => (
            "method.multireference.shift = {kind: real | imaginary, value} or a larger \
             task.active_space",
            "a level shift keeps every denominator away from zero, the real one with a \
             first-order back-correction; the energy then depends on the shift, which is in \
             the run id. Moving the intruding orbital into the active space removes the \
             cause. NEVPT2 on the same CASSCF state has no intruders by construction",
        ),
        SMALL_DENOMINATOR_WARNING => (
            "a larger task.active_space",
            "a perturber this close to the reference belongs in the active space: add the \
             orbital its excitation leaves or enters, and run again",
        ),
        STATES_BELOW_WARNING => (
            "mol.mult of the lower state, or a CASSCF job in the same task.active_space",
            "the selected CI returned the lowest state its starting determinant overlaps. \
             A job at the multiplicity of the lower state starts in its sector; CASSCF \
             solves the whole sector and reports <S^2> of what it finds",
        ),
        SPIN_WARNING => (
            "mol.mult of the state found, or another task.active_space",
            "the sector fixes the spin projection only, and its lowest state has another \
             multiplicity: request that multiplicity to run it from its own high-spin \
             reference, or choose a space in which the state wanted lies lowest. No state \
             averaging or root selection is offered",
        ),
        _ => return Vec::new(),
    };
    vec![Remediation::alternative(code, name, effect)]
}

/// The ways through a factored CASPT2 whose iterations did not converge: the
/// first-order equations by conjugate gradients, or the Lanczos search for
/// the smallest coupled denominator. Both stall on a nearly singular
/// zeroth-order operator, which is what an intruder state is.
fn caspt2_unconverged() -> Vec<Remediation> {
    const TRIGGER: &str = "NUMERIC";
    vec![
        Remediation::patch(
            TRIGGER,
            vec![PatchOp::add(
                "/method/multireference/shift",
                serde_json::json!({"kind": "imaginary", "value": 0.2}),
            )],
            "an imaginary level shift keeps every denominator away from zero, which is what \
             the iteration stalls on; the energy then depends on the shift, which is in the \
             run id and on the result's label",
        )
        .closing_with("success, or NUMERIC again if the reference itself is unsound"),
        Remediation::alternative(
            TRIGGER,
            "a larger task.active_space, or method.method = \"NEVPT2\"",
            "moving the intruding orbital into the active space removes the near-singularity \
             at its cause; NEVPT2 on the same CASSCF state has no intruders by construction \
             and iterates nothing",
        ),
        Remediation::alternative(
            TRIGGER,
            "method.multireference.evaluation = \"frame\"",
            "the reference evaluation diagonalises the zeroth-order operator instead of \
             iterating, and so cannot fail to converge; it holds every orbital in one \
             64-bit word and is offered for at most 32 orbitals in all",
        ),
    ]
}

/// The way through a refusal at the multireference door, or `None` for any
/// other refusal. Keyed by how `multireference::validate_request` begins or
/// phrases its `what`.
fn multireference_unsupported(what: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    if what.starts_with("task.fcidump on ") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/task/fcidump")],
                "the same job without the export; an FCIDUMP is written for a CASSCF, NEVPT2, \
             CASPT2 or SCI energy and for a dense closed-shell resource estimate with \
             task.active_space",
            )
            .closing_with("success, or the code the job has on its own"),
        ]);
    }
    crate::multireference::requested(spec)?;
    if what.starts_with("task.prop = ") && what.contains("with a multireference method") {
        return Some(vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/task/prop", "energy")],
            "the multireference energy at this geometry, which is the one property these \
             methods compute",
        )]);
    }
    if what.starts_with("an open-shell multireference calculation") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/task/active_space/selection", "window")],
                "the window of the ROHF orbitals around the open shells, the one selection an \
             open shell is offered",
            )
            .closing_with("success, or INVALID_INPUT if the counts do not fit the open shells"),
        ]);
    }
    if what.contains("as its mean-field set (engine.auxiliary)") {
        return Some(vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove("/engine/auxiliary")],
            "the default Coulomb-and-exchange fitting set for the mean field; name the \
             correlation-fitting set as engine.auxiliary_correlation if the perturbation theory \
             should read it",
        )]);
    }
    if what.contains("with engine.fock = \"direct\"") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::add(
                    "/engine/cholesky_threshold",
                    qemicore_ints::cholesky::DEFAULT_THRESHOLD,
                )],
                "the Cholesky route: the vectors are decomposed integral-directly and the \
                 factorised methods run from them, with no four-index array at any point",
            ),
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/engine/fock")],
                "the dense exact integrals",
            ),
        ]);
    }
    if what.contains("with engine.fock = ") {
        return Some(vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove("/engine/fock")],
            "the dense exact integrals",
        )]);
    }
    if what.starts_with("a multireference calculation (") && what.ends_with(" orbitals") {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::add("/engine/fock", "df")],
                "the density-fitted route, which forms no four-index array and is admitted by its \
             own storage instead of the dense form's orbital ceiling",
            )
            .closing_with(
                "success, or UNSUPPORTED naming the factorised workspace or rotation ceiling",
            ),
        ]);
    }
    None
}

/// The way through a warning on the vibronic workflow's report. Its
/// remedies are members of the graph's `[vibronic]` table, not of a job, so
/// they are named alternatives.
#[must_use]
pub fn for_vibronic(code: &str) -> Vec<Remediation> {
    match code {
        crate::vibronic::analysis::UNCAPTURED => vec![Remediation::alternative(
            crate::vibronic::analysis::UNCAPTURED,
            "raise vibronic.max_quanta",
            "more final levels in the progression, until their factors sum to the capture floor; \
             the electronic steps are served from the store and only the vibronic step reruns",
        )],
        // A J that is not orthogonal is the harmonic rectilinear model's
        // limit, and nothing in the request lifts it.
        _ => Vec::new(),
    }
}

/// The way through a refusal of the vibronic step.
#[must_use]
pub fn for_vibronic_refusal(error: &QError) -> Vec<Remediation> {
    match error {
        QError::InvalidInput { field, .. } if field == "duschinsky.rotation" => {
            vec![Remediation::alternative(
                "INVALID_INPUT",
                "raise vibronic.max_orthogonality_defect to the reported defect, knowingly",
                "the profile is computed with J treated as orthogonal, an approximation of the \
                 size of the reported defect and labelled so on the result",
            )]
        }
        QError::InvalidInput { field, message }
            if field.starts_with("vibronic.") && message.contains("imaginary mode") =>
        {
            vec![
                Remediation::alternative(
                    "INVALID_INPUT",
                    &format!(
                        "start {field}.geom from a structure displaced along the imaginary mode"
                    ),
                    "the state's optimisation leaves the saddle it converged to; a minimum has no \
                 imaginary mode and the relation can be built",
                )
                .closing_with("success, or INVALID_INPUT if the search returns to the saddle"),
            ]
        }
        _ => Vec::new(),
    }
}

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

/// A target string just loose enough for `hartree`, rounded up to 0.1.
fn target_text(hartree: f64) -> String {
    format!("{:.1} kcal/mol", (kcal(hartree) * 10.0).ceil() / 10.0 + 0.1)
}

fn level_key(rung: &Rung) -> String {
    Calibration::key(rung.model_method(), rung.basis)
}

/// Remove the contract and pin `rung`: the whole job the rung writes, which
/// for the composite is also its focal-point correction, frozen core and
/// fitted route ([`Rung::apply_to`]).
fn pin(trigger: &str, rung: &Rung, effect: &str) -> Remediation {
    let mut ops = vec![
        PatchOp::remove("/task/target"),
        PatchOp::remove("/task/budget"),
        PatchOp::replace("/method/method", rung.method),
        PatchOp::replace("/method/basis", rung.basis),
        PatchOp::add("/method/functional", rung.functional.unwrap_or("")),
        PatchOp::remove("/method/xc"),
    ];
    if let Some(basis) = rung.focal_point {
        ops.push(PatchOp::add("/method/focal_point/basis", basis));
        ops.push(PatchOp::add(
            "/method/frozen_core",
            contract::COMPOSITE_FROZEN_CORE,
        ));
        ops.push(PatchOp::add("/engine/fock", "df"));
    }
    Remediation::patch(trigger, ops, effect)
}

fn target_unreachable(spec: &JobSpec) -> Vec<Remediation> {
    const TRIGGER: &str = "TARGET_UNREACHABLE";
    // The figures the contract selected on: the job's spin class and the
    // row class of its elements, as the resolver decided them.
    let class = JobClass::of(spec);
    let effective_error = |rung: &Rung| effective_error_in(rung, class);
    let predict = crate::settings::rung_predictor(spec);
    let seconds = |rung: &Rung| format!("~{:.1} s predicted", predict(rung));
    let target = spec
        .task
        .target
        .as_deref()
        .and_then(|t| contract::parse_target(t).ok());
    let budget = spec
        .task
        .budget
        .as_deref()
        .and_then(|b| contract::parse_budget(b).ok());
    let tightest = LADDER
        .iter()
        .filter(|rung| predict(rung).is_finite())
        .min_by(|a, b| effective_error(a).total_cmp(&effective_error(b)));
    let Some(tightest) = tightest else {
        return vec![Remediation::alternative(
            TRIGGER,
            "pin a supported method/functional and basis, without task.target or task.budget",
            "no eligible level has a timing model for these controls; explicit pinning does not require a calibrated timing prediction",
        ).closing_with("success, or a typed input/method refusal")];
    };
    let mut out = Vec::new();

    // The target is the problem: loosen it to the tightest promise the ladder
    // makes. With a budget, the budget must admit that rung in the same
    // patch, or the patch would lead straight back here.
    let mut loosen = vec![PatchOp::replace(
        "/task/target",
        target_text(effective_error(tightest)),
    )];
    let mut effect = format!(
        "the tightest promise this build can make: {} at about {:.1} kcal/mol on a \
         relative energy",
        level_key(tightest),
        kcal(effective_error(tightest))
    );
    if budget.is_some_and(|b| predict(tightest) > b) {
        loosen.push(PatchOp::replace(
            "/task/budget",
            format!("{:.0} s", (predict(tightest) * 1.1).ceil()),
        ));
        effect.push_str(", with the budget raised to admit it");
    }
    out.push(Remediation::patch(TRIGGER, loosen, &effect).costing(&seconds(tightest)));

    if let (Some(target), Some(budget)) = (target, budget) {
        out.extend(budget_suggestions(class, target, budget, &predict));
    }

    out.push(
        pin(
            TRIGGER,
            tightest,
            "runs the most accurate level implemented without a promise about the target; \
             the error bar is reported, not contracted",
        )
        .costing(&seconds(tightest)),
    );
    out.push(
        Remediation::alternative(
            TRIGGER,
            "CCSD(T) near the basis-set limit",
            "the level a figure below this build's reference rung needs, chemical accuracy \
             included. This build runs CCSD(T) only as a pinned method \
             (method.method = \"CCSD(T)\", no task.target) on a closed shell in one finite \
             basis; the basis-set extrapolation and the calibration that would let the \
             contract promise a target with it are not in this build",
        )
        .closing_with("UNSUPPORTED"),
    );
    out
}

/// With a budget in play, two more ways: raise it to what the target's level
/// needs, or keep it and take the most accurate level it admits.
fn budget_suggestions(
    class: JobClass,
    target: f64,
    budget: f64,
    predict: &dyn Fn(&Rung) -> f64,
) -> Vec<Remediation> {
    const TRIGGER: &str = "TARGET_UNREACHABLE";
    let effective_error = |rung: &Rung| effective_error_in(rung, class);
    let seconds = |rung: &Rung| format!("~{:.1} s predicted", predict(rung));
    let mut out = Vec::new();
    if let Some(meets) = LADDER
        .iter()
        .filter(|r| effective_error(r) <= target && predict(r).is_finite())
        .min_by(|a, b| predict(a).total_cmp(&predict(b)).then(a.cost.cmp(&b.cost)))
        .filter(|meets| predict(meets) > budget)
    {
        out.push(
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace(
                    "/task/budget",
                    format!("{:.0} s", (predict(meets) * 1.1).ceil()),
                )],
                &format!(
                    "keeps the target; the budget admits {}, the cheapest level that meets it",
                    level_key(meets)
                ),
            )
            .costing(&seconds(meets)),
        );
    }
    if let Some(admitted) = LADDER
        .iter()
        .filter(|r| predict(r) <= budget)
        .min_by(|a, b| effective_error(a).total_cmp(&effective_error(b)))
    {
        out.push(
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace(
                    "/task/target",
                    target_text(effective_error(admitted)),
                )],
                &format!(
                    "keeps the budget; {} is the most accurate level within it, at about \
                     {:.1} kcal/mol",
                    level_key(admitted),
                    kcal(effective_error(admitted))
                ),
            )
            .costing(&seconds(admitted)),
        );
    }
    out
}

/// The way through a misplaced excitation or pair-natural-orbital control:
/// the block on a job that reads none of it, one member on a job that does
/// not read it, or more roots than the excitation space holds.
fn control_block_invalid(field: &str, message: &str) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "INVALID_INPUT";
    let pointer = || format!("/{}", field.replace('.', "/"));
    if field == "task.excitations" || field == "method.pno" {
        return Some(vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove(&pointer())],
            "the same job without the controls it does not read",
        )]);
    }
    if (field.starts_with("task.excitations.") || field.starts_with("method.pno."))
        && message.contains("does not read")
    {
        return Some(vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove(&pointer())],
            "the same job without the control it does not read",
        )]);
    }
    if field == "task.excitations.roots" && message.contains("occupied-virtual pairs") {
        return Some(vec![Remediation::alternative(
            TRIGGER,
            "task.excitations.roots no larger than the excitation space",
            "a linear-response job has one state per occupied-virtual pair and spin at most; \
             ask for no more, or use a larger basis",
        )]);
    }
    None
}

#[allow(clippy::too_many_lines)] // One arm per refused field, in the order of the doors.
fn invalid_input(field: &str, message: &str, spec: &JobSpec) -> Vec<Remediation> {
    const TRIGGER: &str = "INVALID_INPUT";
    if let Some(remediations) = control_block_invalid(field, message) {
        return remediations;
    }
    match field {
        "task.target" if message.contains("asks the engine to choose") => vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/task/target")],
                "runs exactly the pinned level, without a promise about its error",
            ),
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method", json!({}))],
                "drops the pinned level so the accuracy contract chooses one for the target",
            )
            .closing_with("success, or TARGET_UNREACHABLE if no level meets the target"),
        ],
        "task.target" => vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/task/target", example_target(spec))],
            "a readable target: a positive number and a unit, kcal/mol, kJ/mol, eV, mHa or Ha",
        )],
        "task.budget" if message.contains("no task.target") => vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/task/budget")],
                "runs exactly the pinned level; a budget has nothing to choose between",
            ),
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::add("/task/target", example_target(spec))],
                "a target for the budget to meet, so the contract chooses the level",
            )
            .closing_with("success, or TARGET_UNREACHABLE if the budget admits no level"),
        ],
        // The costing block on a job that is not a resource estimate.
        "resource" if spec.resource.is_some() => vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove("/resource")],
            "the same job without the costing block, which only a resource estimate reads",
        )],
        "task.budget" => vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/task/budget", "10 min")],
            "a readable budget: a positive number and a unit, s, min or h",
        )],
        "method.method" if message.contains("unpaired") || message.contains("UHF") => vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method/method", "UHF")],
                "an unrestricted reference for the open shell; the energy is variational \
                 and may be spin-contaminated, which the result reports",
            ),
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method/method", "ROHF")],
                "a spin-pure restricted open-shell reference, above UHF by the relaxation \
                 it forgoes",
            ),
        ],
        // The multireference controls on a method that reads none of them,
        // or one of them on a method that does not read it: the patch takes
        // out what is not read.
        "method.multireference" => vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove("/method/multireference")],
            "the same job without the multireference controls, which its method does not read",
        )],
        _ if field.starts_with("method.multireference.")
            && message.contains("does not read it") =>
        {
            let member = field.trim_start_matches("method.multireference.");
            vec![Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove(&format!("/method/multireference/{member}"))],
                "the same job without the control its method does not read",
            )]
        }
        "task.active_space" if message.contains("needs an active space") => {
            vec![Remediation::alternative(
                TRIGGER,
                "task.active_space = {electrons, orbitals[, selection]}",
                "the active space is a choice about the molecule that the engine does not \
                 make: name the electrons and orbitals, by the window, natural, avas or \
                 entropy selection. Only SCI runs without one",
            )]
        }
        // A dispersion model that is not one: the job without it, and the
        // names it could have been.
        "method.dispersion" => vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/method/dispersion")],
                "the same job without the dispersion correction",
            )
            .closing_with("success, or the code the job has on its own"),
            Remediation::alternative(
                TRIGGER,
                &format!(
                    "method.dispersion in {}",
                    crate::dispersion::MODELS.join(", ")
                ),
                "a correction this build has",
            ),
        ],
        // A malformed environment: there is no number to compute for a
        // missing dielectric constant or an unstated unit, so the one patch
        // offered takes the environment out, and the alternative names the
        // field to supply.
        _ if is_environment_field(field) => {
            let mut out = Vec::new();
            let ops = without_environment(spec);
            if !ops.is_empty() {
                out.push(
                    Remediation::patch(TRIGGER, ops, "the same job in the gas phase")
                        .closing_with(GAS_PHASE_CLOSES),
                );
            }
            out.push(Remediation::alternative(
                TRIGGER,
                &format!("a valid {field}"),
                "method.solvent is cpcm or cosmo and needs method.dielectric, the solvent's \
                 static dielectric constant as a number of at least 1, or smd and needs \
                 method.smd_solvent = water or the descriptors in method.smd; an embedding \
                 block needs unit = angstrom or bohr and at least one finite charge",
            ));
            out
        }
        _ => Vec::new(),
    }
}

/// What taking the environment out of a job leads to: the gas-phase job,
/// which succeeds unless it is refused for a reason of its own.
const GAS_PHASE_CLOSES: &str = "success, or the code the gas-phase job has on its own";

fn is_environment_field(field: &str) -> bool {
    [
        "method.solvent",
        "method.dielectric",
        "method.cavity",
        "method.smd",
        "embedding",
    ]
    .iter()
    .any(|prefix| field.starts_with(prefix))
}

/// The patch that takes the environment out of `spec`: the keys it carries
/// and only those, since removing an absent key is not a patch that applies.
fn without_environment(spec: &JobSpec) -> Vec<PatchOp> {
    let mut ops = without_solvent(spec);
    if spec.embedding.is_some() {
        ops.push(PatchOp::remove("/embedding"));
    }
    ops
}

fn without_solvent(spec: &JobSpec) -> Vec<PatchOp> {
    let mut ops = Vec::new();
    if !spec.method.solvent.is_empty() {
        ops.push(PatchOp::remove("/method/solvent"));
    }
    if spec.method.dielectric.is_some() {
        ops.push(PatchOp::remove("/method/dielectric"));
    }
    if spec.method.cavity.is_some() {
        ops.push(PatchOp::remove("/method/cavity"));
    }
    if spec.method.smd_solvent.is_some() {
        ops.push(PatchOp::remove("/method/smd_solvent"));
    }
    if spec.method.smd.is_some() {
        ops.push(PatchOp::remove("/method/smd"));
    }
    if spec.method.smd_electrostatics.is_some() {
        ops.push(PatchOp::remove("/method/smd_electrostatics"));
    }
    for (present, path) in [
        (spec.method.solvent_name.is_some(), "/method/solvent_name"),
        (spec.method.smd_radii.is_some(), "/method/smd_radii"),
        (
            spec.method.optical_dielectric.is_some(),
            "/method/optical_dielectric",
        ),
        (spec.method.continuum.is_some(), "/method/continuum"),
    ] {
        if present {
            ops.push(PatchOp::remove(path));
        }
    }
    ops
}

/// The way through a refusal that names an environment model, or `None` for
/// any other refusal.
///
/// Keyed by how `environment::validate_request`, the solvation model's own
/// resolver and the coupled-cluster door begin their `what`.
#[allow(clippy::too_many_lines)] // One clause per environment refusal.
fn environment_unsupported(what: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    let solvent = what.starts_with("implicit solvent (")
        || what == "the SMD solvation model"
        || what.starts_with("the named solvent")
        || (what.starts_with("method.cavity.radius_scale") && what.ends_with("with SMD"))
        || (what.starts_with("coupled cluster (") && what.contains("with a solvent model"));
    let embedding =
        what.starts_with("point-charge embedding") || what.starts_with("Gaussian-charge embedding");
    if !(solvent || embedding) {
        return None;
    }
    let mut out = Vec::new();
    if what.contains("together with point-charge embedding") {
        let solvent_ops = without_solvent(spec);
        if !solvent_ops.is_empty() {
            out.push(
                Remediation::patch(
                    TRIGGER,
                    solvent_ops,
                    "the molecule in the external charges alone, without the continuum",
                )
                .closing_with(GAS_PHASE_CLOSES),
            );
        }
        if spec.embedding.is_some() {
            out.push(
                Remediation::patch(
                    TRIGGER,
                    vec![PatchOp::remove("/embedding")],
                    "the molecule in the continuum alone, without the external charges",
                )
                .closing_with(GAS_PHASE_CLOSES),
            );
        }
        return Some(out);
    }
    let ops = without_environment(spec);
    if !ops.is_empty() {
        let patch = Remediation::patch(TRIGGER, ops, "the same job in the gas phase");
        // Dropping an unimplemented model from an otherwise plain job is the
        // gas-phase energy, and that runs.
        out.push(if what == "the SMD solvation model" {
            patch
        } else {
            patch.closing_with(GAS_PHASE_CLOSES)
        });
    }
    if what.contains("with task.prop = ") {
        out.push(Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/task/prop", "energy")],
            "the single-point energy in the environment, which is what is implemented",
        ));
    }
    if what.contains("with a numerical gradient") {
        out.push(Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove("/task/step")],
            "the analytic gradient in the environment, which takes no step",
        ));
    }
    if what.contains("with a stability analysis") {
        out.push(Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace(
                "/engine/stability",
                json!({ "mode": "off" }),
            )],
            "the energy in the environment without the analysis the drivers decline there",
        ));
    }
    if what.starts_with("the named solvent") && what.ends_with("(method.smd_solvent)") {
        out.push(
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/method/smd_solvent", "water")],
                "SMD in water",
            )
            .closing_with(GAS_PHASE_CLOSES),
        );
        out.push(Remediation::alternative(
            TRIGGER,
            "method.smd = {dielectric, refractive_index, acidity, basicity, surface_tension, \
             aromatic_carbon_fraction, halogen_fraction} in place of method.smd_solvent",
            "SMD in that solvent, given by the descriptors the table does not have",
        ));
    }
    if what.starts_with("method.cavity.radius_scale") {
        out.push(
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/method/cavity/radius_scale")],
                "SMD on its own cavity of unscaled intrinsic Coulomb radii",
            )
            .closing_with(GAS_PHASE_CLOSES),
        );
    }
    if what == "the SMD solvation model" {
        out.push(Remediation::alternative(
            TRIGGER,
            "method.solvent = cpcm or cosmo, with method.dielectric",
            "the conductor-like electrostatics this build has; neither carries SMD's \
             non-electrostatic terms",
        ));
    }
    Some(out)
}

/// The numerical correlated route's refusals: the same job without the
/// member that was refused, or its energy.
fn numerical_derivative_unsupported(what: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    let numerical = what.contains("a numerical ") && what.contains(" derivative (task.prop = ");
    let elsewhere = what.starts_with("an elastic band (task.prop = \"neb\") on a numerical")
        || (what.starts_with("a derivative of a ") && what.contains(" energy (task.prop = "));
    if !(numerical || elsewhere) {
        return None;
    }
    let mut out = vec![Remediation::patch(
        TRIGGER,
        vec![PatchOp::replace("/task/prop", "energy")],
        "the correlated energy at this geometry, without its derivative",
    )];
    let engine = &spec.engine;
    let drop = |present: bool, path: &str, ops: &mut Vec<PatchOp>| {
        if present {
            ops.push(PatchOp::remove(path));
        }
    };
    let mut ops = Vec::new();
    if what.starts_with("IR intensities") {
        drop(
            engine.ir_response.is_some(),
            "/engine/ir_response",
            &mut ops,
        );
        drop(engine.ir_step.is_some(), "/engine/ir_step", &mut ops);
    } else if what.starts_with("Raman activities") {
        drop(engine.raman_step.is_some(), "/engine/raman_step", &mut ops);
        drop(
            engine.raman_field.is_some(),
            "/engine/raman_field",
            &mut ops,
        );
        drop(
            engine.raman_intensity.is_some(),
            "/engine/raman_intensity",
            &mut ops,
        );
    } else if what.starts_with("an analytic Hessian") {
        drop(
            engine.hessian_response.is_some(),
            "/engine/hessian_response",
            &mut ops,
        );
    } else if what.contains("with frozen natural orbitals") {
        drop(
            spec.method.fno_threshold.is_some(),
            "/method/fno_threshold",
            &mut ops,
        );
    } else if what.contains("on a factorised coupled-cluster route") {
        drop(engine.fock.is_some(), "/engine/fock", &mut ops);
        drop(
            engine.cholesky_threshold.is_some(),
            "/engine/cholesky_threshold",
            &mut ops,
        );
    }
    if !ops.is_empty() {
        out.insert(
            0,
            Remediation::patch(
                TRIGGER,
                ops,
                "the numerical correlated derivative without the member it cannot carry",
            )
            .closing_with("success, or the code the job has on its own"),
        );
    }
    if what.contains("on a pair-natural-orbital level") {
        let canonical = if spec.method.method.eq_ignore_ascii_case("PNO-CCSD(T)") {
            "CCSD(T)"
        } else {
            "CCSD"
        };
        let mut ops = vec![PatchOp::replace("/method/method", canonical)];
        if spec.method.pno.is_some() {
            ops.push(PatchOp::remove("/method/pno"));
        }
        out.push(Remediation::patch(
            TRIGGER,
            ops,
            "canonical coupled cluster, whose numerical gradient is wired",
        ));
    }
    Some(out)
}

/// The costing block's refusals (`resource.qec_scheme`, the block on a
/// route it is not wired for, cultivation beside a 15-to-1-only control):
/// the same job without the member that was refused.
fn costing_unsupported(what: &str, spec: &JobSpec) -> Option<Vec<Remediation>> {
    const TRIGGER: &str = "UNSUPPORTED";
    // A code with no logical operations under a resource estimate, or a
    // costing choice where it is not wired: the same job without it.
    if what.starts_with("resource.qec_scheme = ") && spec.resource.is_some() {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/resource/qec_scheme")],
                "the same estimate under the surface code, the default",
            )
            .closing_with("success, or the code the job has on its own"),
        ]);
    }
    if what.starts_with("the resource block with ") && spec.resource.is_some() {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/resource")],
                "the same job costed under the default code and factory model",
            )
            .closing_with("success, or the code the job has on its own"),
        ]);
    }
    if what.ends_with("with resource.factory_model = \"cultivation\"") && spec.resource.is_some() {
        return Some(vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/resource/factory_model")],
                "the same job with the 15-to-1 factory scenario, which the control costs",
            )
            .closing_with("success, or the code the job has on its own"),
        ]);
    }
    None
}

fn unsupported(what: &str, spec: &JobSpec) -> Vec<Remediation> {
    const TRIGGER: &str = "UNSUPPORTED";
    // A dispersion correction the job cannot carry, by the door's words or
    // the library's: the same job without it.
    if spec.method.dispersion.is_some()
        && (what.starts_with("method.dispersion = ")
            || what.starts_with("D3(BJ)")
            || what.starts_with("D4 "))
    {
        return vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::remove("/method/dispersion")],
                "the same job without the dispersion correction",
            )
            .closing_with("success, or the code the job has on its own"),
            Remediation::alternative(
                TRIGGER,
                &format!(
                    "method.dispersion on task.prop = {} with method.functional = {}, or on \
                     {}",
                    crate::dispersion::PROPERTIES.join(", "),
                    crate::dispersion::FUNCTIONALS.join(", "),
                    crate::dispersion::HARTREE_FOCK
                ),
                "what the correction is wired for",
            ),
        ];
    }
    if let Some(remediations) = costing_unsupported(what, spec) {
        return remediations;
    }
    // `task.prop = "dipole"` asks for a correlated level's finite-field
    // dipole (`field_dipole`); a mean-field level carries its dipole on
    // every energy job.
    if what.starts_with("task.prop = \"dipole\" with method ") {
        return vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/task/prop", "energy")],
                "the energy job at the same level, whose result carries the reference's \
                 dipole in props.dipole",
            )
            .closing_with("success, or the code the job has on its own"),
            Remediation::alternative(
                TRIGGER,
                "task.prop = \"dipole\" with method.method = MP2, CCSD, CCSD(T), CASSCF, \
                 NEVPT2 or CASPT2",
                "the finite-field dipole of a correlated or multireference energy",
            ),
        ];
    }
    if what.starts_with("property ") {
        return vec![
            Remediation::patch(
                TRIGGER,
                vec![PatchOp::replace("/task/prop", "energy")],
                "a single-point energy at the same level; the other properties this build \
                 computes are listed by `qemicore capabilities`",
            ),
            Remediation::alternative(
                TRIGGER,
                &format!("task.prop in {}", crate::execute::PROPERTIES.join(", ")),
                "what this build computes",
            ),
        ];
    }
    if what.starts_with("functional ") {
        return vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/method/functional", "PBE0")],
            "a functional this build has (SVWN, PBE, PBE0, B3LYP, BLYP), or compose one \
             with the xc block",
        )];
    }
    if let Some(remediations) = environment_unsupported(what, spec) {
        return remediations;
    }
    if let Some(remediations) = excitation_unsupported(what, spec) {
        return remediations;
    }
    if let Some(remediations) = multireference_unsupported(what, spec) {
        return remediations;
    }
    if let Some(remediations) = numerical_derivative_unsupported(what, spec) {
        return remediations;
    }
    if what.starts_with("complete-basis-set extrapolation")
        || what == "a gradient of an extrapolated energy"
    {
        let largest = crate::settings::largest_rung(&spec.method.basis);
        return vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/method/basis", largest.as_str())],
            "the largest rung of the extrapolation on its own, which this property supports",
        )];
    }
    if what.starts_with("a density-fitted correlation energy") {
        return vec![Remediation::patch(
            TRIGGER,
            vec![PatchOp::remove("/engine/fock")],
            "the workflow's default build, which is exact integrals when the basis has no \
             matched RI set",
        )];
    }
    Vec::new()
}

/// What the plan asks for with `engine.fock` set to `route`, and for the
/// request as it stands with `None`: the route the plan resolved and its
/// bytes. `None` when the request cannot be planned (the refusal then came
/// from somewhere a plan does not reach).
fn planned_memory(spec: &JobSpec, route: Option<&str>) -> Option<(String, u64)> {
    let mut patched = spec.clone();
    if let Some(route) = route {
        patched.engine.fock = Some(route.to_owned());
    }
    let plan = crate::plan::plan(&patched, u64::MAX).ok()?;
    Some((plan.memory.fock, plan.memory.required_bytes))
}

fn memory_exceeded(spec: &JobSpec, requested_bytes: u64, available_bytes: u64) -> Vec<Remediation> {
    const TRIGGER: &str = "MEM_EXCEEDED";
    let fock = spec.engine.fock.as_deref().unwrap_or("");
    // The route the request already takes, which may be one the plan chose
    // for it: a job with no `engine.fock` whose dense integrals do not fit is
    // fitted already, and telling it to fit is no way through.
    let standing = planned_memory(spec, None);
    // Whether naming `route` asks for less than the request does now, and
    // whether what it then asks for fits the room the refusal reported. A
    // request that cannot be planned keeps the ways through it always had.
    let helps = |route: &str| -> Option<bool> {
        let Some((resolved, required)) = &standing else {
            return Some(true);
        };
        if resolved.eq_ignore_ascii_case(route) {
            return None;
        }
        let (_, with_route) = planned_memory(spec, Some(route))?;
        (with_route < *required).then_some(with_route <= available_bytes)
    };
    let still = "MEM_EXCEEDED still, by less: the request asks for more than the ceiling with \
                 it too, so raise --memory-gib as well";
    let mut out = Vec::new();
    if !fock.eq_ignore_ascii_case("df")
        && let Some(fits) = helps("df")
    {
        let way = Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/engine/fock", "df")],
            "density fitting: the three-index tensor in place of the n^4 array, the \
             fitting error budgeted as a heuristic term of order 1e-4 Ha",
        );
        out.push(way.closing_with(if fits {
            "success, or MEM_EXCEEDED if the fitted tensor does not fit either"
        } else {
            still
        }));
    }
    if !fock.eq_ignore_ascii_case("direct")
        && let Some(fits) = helps("direct")
    {
        let way = Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/engine/fock", "direct")],
            "integral-direct: no array at all, every integral recomputed each iteration, \
             exact and several times slower",
        )
        .costing("several times the dense wall time");
        out.push(if fits { way } else { way.closing_with(still) });
    }
    // The refusal carries the allocation and the room that was left, not the
    // ceiling in force, so the figure is the increase the request needs, in
    // the whole GiB the flag takes.
    let raise_gib = requested_bytes
        .saturating_sub(available_bytes)
        .div_ceil(1 << 30)
        .max(1);
    out.push(Remediation::alternative(
        TRIGGER,
        &format!("raise --memory-gib by at least {raise_gib}"),
        "a ceiling the request fits under, if the machine has it",
    ));
    out
}

fn scf_no_convergence() -> Vec<Remediation> {
    const TRIGGER: &str = "SCF_NO_CONV";
    vec![
        Remediation::patch(
            TRIGGER,
            vec![PatchOp::add("/engine/second_order/mode", "always")],
            "Newton steps from the first iteration: quadratically convergent near a \
             solution, each step a few Fock builds",
        )
        .costing("a few Fock builds per iteration"),
        Remediation::patch(
            TRIGGER,
            vec![PatchOp::add("/engine/level_shift", 0.5)],
            "a level shift of 0.5 Ha on the virtual space, which damps the oscillation \
             between near-degenerate occupations at the price of slower convergence",
        ),
    ]
}

fn scf_unstable(trigger: &str, kind: &str, spec: &JobSpec) -> Vec<Remediation> {
    let mut out = vec![Remediation::patch(
        trigger,
        vec![PatchOp::add("/engine/stability/mode", "follow")],
        "follows the instability down to the lower solution and converges there; the \
         result records what was followed",
    )];
    let restricted = matches!(
        spec.method.method.to_ascii_uppercase().as_str(),
        "HF" | "RHF"
    );
    if restricted
        && (kind.contains("UHF") || kind.contains("unrestricted") || kind.contains("triplet"))
    {
        out.push(Remediation::patch(
            trigger,
            vec![PatchOp::replace("/method/method", "UHF")],
            "an unrestricted reference, which can hold the broken-symmetry solution the \
             restricted one is unstable towards",
        ));
    }
    out
}

fn target_missed(result: &CalcResult, spec: &JobSpec) -> Vec<Remediation> {
    const TRIGGER: &str = "TARGET_MISSED";
    let Some(rung) = LADDER.iter().find(|r| level_key(r) == result.plan.level) else {
        return Vec::new();
    };
    // The run's own terms, as the contract's second look counts them.
    let own = crate::execute::own_terms(&result.unc, rung);
    let claimed = effective_error_in(rung, JobClass::of(spec)) + own;
    vec![
        Remediation::patch(
            TRIGGER,
            vec![PatchOp::replace("/task/target", target_text(claimed))],
            &format!(
                "a target this run's claim meets: its calibrated error plus its own terms, \
                 {:.1} kcal/mol",
                kcal(claimed)
            ),
        ),
        pin(
            TRIGGER,
            rung,
            "runs this level without a promise about the target; the error bar is \
             reported, not contracted",
        ),
    ]
}
