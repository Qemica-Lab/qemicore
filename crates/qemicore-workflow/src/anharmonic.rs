//! Anharmonic jobs: `task.prop = "anharmonic"`.
//!
//! The methods themselves live in [`qemicore_opt::anharmonic`], each with its
//! own card. This module is the job layer's side of them: which requests name
//! the analysis, which of those this build runs, and how a stationary
//! geometry and an analytic gradient become the block a result carries.
//!
//! # What runs
//!
//! At the geometry the job is given — it is not optimised, as a frequency
//! job's is not — on the job's own Hartree–Fock or Kohn–Sham level:
//!
//! 1. the finite-difference Hessian and its normal modes, exactly as a
//!    `frequencies` job computes them (`engine.hessian_step`);
//! 2. the quartic force field, by differencing the **analytic** gradient
//!    along those modes: `2M² + 2M + 1` gradients for `M` modes
//!    ([`force_field`]), and `8·C(M,3)` more for the quartic constants with
//!    four distinct indices when `engine.anharmonic.four_mode_quartic` asks
//!    (at most [`force_field::MAX_FOUR_MODE_MODES`] modes);
//! 3. second-order vibrational perturbation theory on it ([`vpt2`]), and,
//!    when `engine.anharmonic.gvpt2` asks, the same theory with its Fermi
//!    resonances detected, deperturbed and diagonalised in their polyads
//!    ([`gvpt2`]), reported beside it;
//! 4. the Watson Hamiltonian with `levels` oscillator functions a mode
//!    ([`watson`]), its ground-state VSCF ([`vscf`]) and the VCI in those
//!    modals ([`vci`]) — or, when `engine.anharmonic.selected_vci` asks,
//!    heat-bath selected VCI in its place, the dense VCI then neither run
//!    nor admitted against its configuration ceiling;
//! 5. what that same Hamiltonian costs on qubits ([`bosonic_resource`]) — a
//!    count for the vibrational problem, reported in its own sub-block and
//!    never mixed with an electronic resource estimate.
//!
//! The displaced gradients are evaluated one after another. The force field
//! would take them concurrently, with the same bits; each is a whole SCF
//! that is itself threaded, and one at a time is what keeps the job's memory
//! that of a single gradient, which is what its plan prices.
//!
//! # What is refused, and where
//!
//! In `validate_request`, which every entry point calls: a level with no
//! analytic gradient — the force field would then be finite differences of
//! finite differences, `O(M²)` of them, whose third and fourth derivatives
//! are noise — and every route that has its own property table. In
//! `admit_geometry`, from the structure alone and so in the plan too: a
//! linear polyatomic, an atom, and more modes than
//! [`qemicore_opt::anharmonic::MAX_MODES`]. By the run: a geometry that is not
//! stationary, checked on one gradient before the Hessian is paid for; modes
//! that are exactly degenerate, checked on the harmonic wavenumbers before
//! the force field is; and everything the methods themselves refuse.

use std::fmt::Write as _;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{
    AnharmonicGvpt2Spec, AnharmonicSpec, AnharmonicVciSpec, JobSpec,
};
use qemicore_common::schema::result::{
    AnharmonicInfo, BosonicEncodingInfo, BosonicResourceInfo, ForceConstant, ForceFieldInfo,
    Gvpt2Candidate, Gvpt2Info, Gvpt2Level, ResonanceInfo, VciContribution, VciInfo, VciLevel,
    VciState, Vpt2Info, VscfInfo,
};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_opt::anharmonic::displacements::Point;
use qemicore_opt::anharmonic::force_field::{self, QuarticForceField};
use qemicore_opt::anharmonic::{
    self, OmittedTerm, bosonic_resource, gvpt2, vci, vpt2, vscf, watson,
};
use qemicore_opt::vibrations::Vibrations;

pub(crate) mod extended;
mod quantum;

pub(crate) use extended::LowLevel;

/// The property this module answers to.
pub const PROPERTY: &str = "anharmonic";

/// Oscillator functions kept in every mode when the job names no count.
///
/// The job layer's own default: the methods take the count as an argument and
/// have none. Eight holds the fundamentals and first overtones of a
/// semi-rigid molecule converged in the basis, and is the count the methods'
/// own validation runs at.
pub const DEFAULT_LEVELS: usize = 8;

/// Most cubic, and most quartic, force constants a result lists.
///
/// Every unique non-zero constant is listed when there are no more than
/// this; above it, this many of largest magnitude, and the result says which.
/// The counts of all of them are always reported. A field of
/// [`anharmonic::MAX_MODES`] modes holds tens of thousands of cubic
/// constants, and a result is a document.
pub const LISTED_CONSTANTS: usize = 512;

/// Which qubit encodings of the vibrational Hamiltonian a job reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Encodings {
    /// One qubit per level.
    Unary,
    /// Levels as binary integers.
    Binary,
    /// Both.
    Both,
}

/// The spellings of [`Encodings`].
const ENCODINGS: [(&str, Encodings); 3] = [
    ("unary", Encodings::Unary),
    ("binary", Encodings::Binary),
    ("both", Encodings::Both),
];

/// The spellings of [`gvpt2::Treatment`].
const TREATMENTS: [(&str, gvpt2::Treatment); 3] = [
    ("flag", gvpt2::Treatment::Flag),
    ("deperturbed", gvpt2::Treatment::Deperturbed),
    ("variational", gvpt2::Treatment::Variational),
];

/// The controls an anharmonic job runs with: the methods' own defaults with
/// whatever `engine.anharmonic` set written over them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Controls {
    /// Force-field displacement, in dimensionless normal coordinates.
    pub(crate) step: f64,
    /// Oscillator functions kept in every mode.
    pub(crate) levels: usize,
    /// The VCI truncation and how many states it reports.
    pub(crate) vci: vci::Settings,
    /// Two-level error at which VPT2 reports a resonance, in cm⁻¹.
    pub(crate) resonance_threshold: f64,
    /// The encodings costed.
    pub(crate) encodings: Encodings,
    /// Whether the quartic constants with four distinct indices are
    /// differenced too.
    pub(crate) four_mode_quartic: bool,
    /// The resonance-treated perturbation theory, when asked for.
    pub(crate) gvpt2: Option<gvpt2::Settings>,
    /// Whether the bosonic simulation runs beside VCI (research).
    pub(crate) quantum: bool,
    /// The wavepacket along one mode, when asked for.
    pub(crate) wavepacket: Option<quantum::Wavepacket>,
    /// The newer opt-in controls (intensities, resonances, threshold-free
    /// levels, selected VCI, ensemble, hybrid level, partition).
    pub(crate) extended: extended::Extended,
}

impl Controls {
    /// Whether the dense VCI runs: always, unless
    /// `engine.anharmonic.selected_vci` replaces it.
    pub(crate) fn dense_vci(&self) -> bool {
        self.extended.selected_vci.is_none()
    }
}

/// Whether a job asks for the anharmonic analysis.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == PROPERTY
}

fn invalid(member: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("engine.anharmonic{member}"),
        message,
    }
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

fn count(member: &str, value: u32, least: usize, most: usize) -> Result<usize> {
    usize::try_from(value)
        .ok()
        .filter(|n| (least..=most).contains(n))
        .ok_or_else(|| {
            invalid(
                member,
                format!("expected a count between {least} and {most}; got {value}"),
            )
        })
}

/// Resolve `engine.anharmonic`: every member against its default.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the member for a value out of
/// range or an unknown spelling.
pub(crate) fn controls(spec: &JobSpec) -> Result<Controls> {
    let empty = AnharmonicSpec::default();
    let block = spec.engine.anharmonic.as_ref().unwrap_or(&empty);
    let mut resolved = Controls {
        step: force_field::DEFAULT_STEP,
        levels: DEFAULT_LEVELS,
        vci: vci::Settings::default(),
        resonance_threshold: vpt2::DEFAULT_RESONANCE_THRESHOLD,
        encodings: Encodings::Both,
        four_mode_quartic: block.four_mode_quartic.unwrap_or(false),
        gvpt2: block.gvpt2.as_ref().map(resonances).transpose()?,
        quantum: block.quantum.unwrap_or(false),
        wavepacket: block
            .wavepacket
            .as_ref()
            .map(quantum::wavepacket_controls)
            .transpose()?,
        extended: extended::resolve(spec, block)?,
    };
    if let Some(step) = block.step {
        if !(step.is_finite() && (force_field::MIN_STEP..=force_field::MAX_STEP).contains(&step)) {
            return Err(invalid(
                ".step",
                format!(
                    "a displacement in dimensionless normal coordinates between {} and {}: \
                     below it the fourth differences are round-off, above it they are not \
                     derivatives at the reference; got {step:e}",
                    force_field::MIN_STEP,
                    force_field::MAX_STEP
                ),
            ));
        }
        resolved.step = step;
    }
    if let Some(levels) = block.levels {
        resolved.levels = count(".levels", levels, watson::MIN_LEVELS, watson::MAX_LEVELS)?;
    }
    if block.vci.is_some() && resolved.extended.selected_vci.is_some() {
        return Err(invalid(
            ".vci",
            "selected_vci replaces the dense VCI, which then does not run: its truncation would \
             be accepted and discarded. Drop engine.anharmonic.vci, or drop selected_vci to run \
             the dense VCI"
                .to_owned(),
        ));
    }
    if let Some(limits) = block.vci.as_ref() {
        if let Some(quanta) = limits.max_total_quanta {
            resolved.vci.max_total_quanta = count(
                ".vci.max_total_quanta",
                quanta,
                1,
                watson::MAX_LEVELS * anharmonic::MAX_MODES,
            )?;
        }
        if let Some(modes) = limits.max_excited_modes {
            resolved.vci.max_excited_modes =
                count(".vci.max_excited_modes", modes, 1, anharmonic::MAX_MODES)?;
        }
        if let Some(states) = limits.states {
            resolved.vci.states = count(".vci.states", states, 1, vci::MAX_CONFIGURATIONS)?;
        }
    }
    // The convergence sequence is the method's default length, shortened to
    // what a low total-quanta limit leaves room for: it reports the last few
    // limits, and there are only `max_total_quanta + 1` of them.
    resolved.vci.convergence_levels = resolved
        .vci
        .convergence_levels
        .min(resolved.vci.max_total_quanta + 1);
    if let Some(threshold) = block.resonance_threshold {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(invalid(
                ".resonance_threshold",
                format!("expected a positive finite two-level error in cm^-1; got {threshold:e}"),
            ));
        }
        resolved.resonance_threshold = threshold;
    }
    if let Some(given) = block.encoding.as_deref() {
        resolved.encodings = ENCODINGS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(given))
            .map(|(_, encodings)| *encodings)
            .ok_or_else(|| {
                invalid(
                    ".encoding",
                    format!("expected one of unary, binary, both; got {given:?}"),
                )
            })?;
    }
    Ok(resolved)
}

/// Resolve `engine.anharmonic.gvpt2` against the method's defaults.
fn resonances(block: &AnharmonicGvpt2Spec) -> Result<gvpt2::Settings> {
    let mut settings = gvpt2::Settings::default();
    if let Some(given) = block.treatment.as_deref() {
        settings.treatment = TREATMENTS
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(given))
            .map(|(_, treatment)| *treatment)
            .ok_or_else(|| {
                invalid(
                    ".gvpt2.treatment",
                    format!("expected one of flag, deperturbed, variational; got {given:?}"),
                )
            })?;
    }
    if let Some(window) = block.max_detuning {
        if !(window.is_finite() && window > 0.0) {
            return Err(invalid(
                ".gvpt2.max_detuning",
                format!("expected a positive finite detuning window in cm^-1; got {window:e}"),
            ));
        }
        settings.max_detuning = window;
    }
    if let Some(threshold) = block.two_level_threshold {
        if !(threshold.is_finite() && threshold >= 0.0) {
            return Err(invalid(
                ".gvpt2.two_level_threshold",
                format!(
                    "expected a nonnegative finite two-level error in cm^-1; got {threshold:e}"
                ),
            ));
        }
        settings.two_level_threshold = threshold;
    }
    Ok(settings)
}

/// The spelling of a treatment.
fn treatment_name(treatment: gvpt2::Treatment) -> &'static str {
    TREATMENTS
        .iter()
        .find(|(_, t)| *t == treatment)
        .map_or("variational", |(name, _)| name)
}

/// The block the canonical document carries: every control, resolved — so a
/// default spelled out and a default left out are one job, and the run id
/// records what ran.
pub(crate) fn canonical_block(resolved: &Controls) -> AnharmonicSpec {
    let narrowed = |n: usize| u32::try_from(n).ok();
    let mut block = AnharmonicSpec {
        step: Some(resolved.step),
        levels: narrowed(resolved.levels),
        // The dense VCI's truncation, unless selected VCI replaces it (and
        // its truncation, which would not run, is not part of the job).
        vci: resolved.dense_vci().then(|| AnharmonicVciSpec {
            max_total_quanta: narrowed(resolved.vci.max_total_quanta),
            // The method's "no restriction" is `usize::MAX`, which the
            // document spells by leaving the member out.
            max_excited_modes: (resolved.vci.max_excited_modes <= anharmonic::MAX_MODES)
                .then(|| narrowed(resolved.vci.max_excited_modes))
                .flatten(),
            states: narrowed(resolved.vci.states),
        }),
        resonance_threshold: Some(resolved.resonance_threshold),
        encoding: ENCODINGS
            .iter()
            .find(|(_, encodings)| *encodings == resolved.encodings)
            .map(|(name, _)| (*name).to_owned()),
        // Written only when asked for, so that the identity of every job
        // from before these controls existed is unchanged.
        four_mode_quartic: resolved.four_mode_quartic.then_some(true),
        gvpt2: resolved.gvpt2.map(|settings| AnharmonicGvpt2Spec {
            treatment: Some(treatment_name(settings.treatment).to_owned()),
            max_detuning: Some(settings.max_detuning),
            two_level_threshold: Some(settings.two_level_threshold),
        }),
        quantum: resolved.quantum.then_some(true),
        wavepacket: resolved
            .wavepacket
            .as_ref()
            .map(quantum::canonical_wavepacket),
        ..AnharmonicSpec::default()
    };
    // The newer members, each written only when asked for, so that the
    // identity of every job from before they existed is unchanged.
    extended::canonical(&resolved.extended, &mut block);
    block
}

/// Why a numerical gradient is refused; shared with the capabilities
/// document.
pub(crate) const GRADIENT_HINT: &str = "the force field differences the gradient 2M^2 + 2M + 1 times for M \
    modes and takes third and fourth derivatives of the energy from the differences. From a \
    finite-difference gradient each of those is 6N energies, finite differences of finite \
    differences, O(M^2) of them, and the constants would be the noise of the inner difference. \
    Analytic gradients exist for RHF and UHF, for ROHF over exact integrals, and for every \
    functional on a restricted closed-shell or an unrestricted reference; name one of those, \
    and drop task.step, which asks for the numerical gradient";

/// Where the analysis runs, as the refusal of every other route states it.
const ROUTES: &str = "the anharmonic analysis runs on an isolated all-electron molecule at a \
    Hartree-Fock or Kohn-Sham level through the ordinary molecular route, where the \
    analytic gradient it differences lives";

/// The door every request goes through before it is routed.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the analysis and what it cannot be
/// combined with, and [`QError::InvalidInput`] naming the field for a
/// misplaced block or a control out of range.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec) {
        if spec.engine.anharmonic.is_some() {
            return Err(invalid(
                "",
                format!(
                    "the anharmonic controls belong to task.prop = \"anharmonic\"; task.prop is \
                     {:?}, which reads none of them. Drop the block",
                    spec.task.prop
                ),
            ));
        }
        return Ok(());
    }
    for (route, taken) in [
        (
            "a periodic cell or a crystal format",
            crate::periodic::requested(spec),
        ),
        (
            "a retained interaction (engine.interaction)",
            crate::interaction::requested(spec),
        ),
        (
            "an effective core potential (ECP method or method.ecp)",
            crate::ecp::requested(spec),
        ),
        (
            "an X2C Hamiltonian or an explicit nuclear model",
            crate::x2c::requested(spec),
        ),
    ] {
        if taken {
            return Err(refuse(
                format!(
                    "anharmonic vibrational analysis (task.prop = \"anharmonic\") with {route}"
                ),
                ROUTES,
            ));
        }
    }
    if spec.method.basis.contains('[') {
        return Err(refuse(
            format!(
                "anharmonic vibrational analysis (task.prop = \"anharmonic\") of an \
                 extrapolated energy ({})",
                spec.method.basis
            ),
            "the force field differences a gradient, and a basis-set ladder has none; name one \
             basis set",
        ));
    }
    if !crate::settings::uses_analytic_gradient(spec) {
        return Err(refuse(
            format!(
                "anharmonic vibrational analysis (task.prop = \"anharmonic\") from a numerical \
                 gradient ({}{})",
                spec.method.method,
                if spec.task.step.is_some() {
                    ", task.step set"
                } else {
                    ""
                }
            ),
            GRADIENT_HINT,
        ));
    }
    let resolved = controls(spec)?;
    if let Some(level) = resolved.extended.hybrid.as_ref() {
        extended::validate_hybrid(spec, level)?;
    }
    Ok(())
}

/// Vibrational modes a structure has, with the refusals that follow from the
/// structure alone: an atom, a linear polyatomic, and more modes than the
/// methods accept. The plan and the run both ask, before anything is
/// computed.
///
/// Linearity is decided here from the coordinates — every atom within
/// `1e-8` of the line through the first two, relative to the molecule's
/// extent. A structure bent by less than that and found linear by the
/// vibrational analysis is refused by the force field instead, in the same
/// words, after its Hessian.
///
/// # Errors
/// Returns [`QError::Unsupported`] for a linear polyatomic and
/// [`QError::InvalidInput`] for an atom or too many modes.
pub(crate) fn admit_geometry(mol: &Molecule) -> Result<usize> {
    let atoms = mol.atoms.len();
    if atoms < 2 {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: "an anharmonic analysis needs a molecule: a single atom has no vibration"
                .into(),
        });
    }
    if atoms == 2 {
        return Ok(1);
    }
    let at = |i: usize| {
        let p = &mol.atoms[i].position;
        [p.x, p.y, p.z]
    };
    let origin = at(0);
    let from_origin = |i: usize| {
        let p = at(i);
        [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]]
    };
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let axis = from_origin(1);
    let extent = (1..atoms).map(|i| norm(from_origin(i))).fold(0.0, f64::max);
    let off_axis = (2..atoms)
        .map(|i| {
            let v = from_origin(i);
            norm([
                axis[1] * v[2] - axis[2] * v[1],
                axis[2] * v[0] - axis[0] * v[2],
                axis[0] * v[1] - axis[1] * v[0],
            ]) / norm(axis)
        })
        .fold(0.0, f64::max);
    if off_axis <= 1e-8 * extent {
        return Err(refuse(
            "anharmonic force field of a linear polyatomic molecule".into(),
            "degenerate bending modes carry vibrational angular momentum that the \
             nonlinear-molecule Watson Hamiltonian of this family does not represent",
        ));
    }
    let modes = 3 * atoms - 6;
    if modes > anharmonic::MAX_MODES {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: format!(
                "{atoms} atoms have {modes} vibrational modes, above the ceiling of {} ({} \
                 gradients): the force field's cost is the gradient count, and a larger \
                 request is a mistake, not a longer job",
                anharmonic::MAX_MODES,
                force_field::gradient_evaluations(anharmonic::MAX_MODES).unwrap_or(usize::MAX)
            ),
        });
    }
    Ok(modes)
}

/// Bytes the analysis is admitted for beyond one gradient's own storage: the
/// force field's tables — with the four-mode constants' when they are asked
/// for ([`force_field::workspace_bytes_with`]) — and the VCI matrix at the
/// job's truncation, unless selected VCI replaces the dense VCI (its sparse
/// workspace is not counted; [`cost_note`] says so).
///
/// # Errors
/// The refusals of [`force_field::workspace_bytes_with`], and
/// [`QError::InvalidInput`] for four-mode constants asked of more than
/// [`force_field::MAX_FOUR_MODE_MODES`] modes or, for the dense VCI, a
/// truncation above [`vci::MAX_CONFIGURATIONS`], each of which the run would
/// refuse after the Hessian or the force field.
pub(crate) fn workspace_bytes(resolved: &Controls, modes: usize) -> Result<u64> {
    if resolved.four_mode_quartic && modes > force_field::MAX_FOUR_MODE_MODES {
        return Err(invalid(
            ".four_mode_quartic",
            format!(
                "the four-mode quartic constants are differenced for at most {} modes; this \
                 molecule has {modes}, for which they would cost {} further gradients",
                force_field::MAX_FOUR_MODE_MODES,
                force_field::four_mode_evaluations(modes).unwrap_or(usize::MAX)
            ),
        ));
    }
    extended::admit(&resolved.extended, modes)?;
    if resolved.quantum {
        quantum::admit_vibrational(resolved.levels, modes)?;
    }
    if let Some(wavepacket) = resolved.wavepacket.as_ref() {
        quantum::admit_mode(wavepacket, modes)?;
    }
    if !resolved.dense_vci() {
        // Selected VCI in place of the dense VCI: no dense matrix, and no
        // configuration ceiling but its own max_configurations. Its sparse
        // workspace (the selected space, the sparse Hamiltonian over it and
        // the perturbers of the second-order correction) depends on how many
        // configurations the selection keeps and on the force field's
        // monomials, neither known before the run, and is not counted here;
        // the plan's cost statement says so.
        return force_field::workspace_bytes_with(modes, resolved.four_mode_quartic);
    }
    let levels = vec![resolved.levels; modes];
    let configurations = vci::configuration_count(
        &levels,
        resolved.vci.max_total_quanta,
        resolved.vci.max_excited_modes,
    )
    .ok_or_else(|| {
        invalid(
            ".vci",
            format!(
                "the truncation holds more than {} configurations for {modes} modes of {} \
                 levels; lower vci.max_total_quanta, vci.max_excited_modes or levels",
                vci::MAX_CONFIGURATIONS,
                resolved.levels
            ),
        )
    })?;
    Ok(
        force_field::workspace_bytes_with(modes, resolved.four_mode_quartic)?
            .saturating_add(vci::workspace_bytes(configurations)),
    )
}

/// Why a plan carries no time for an anharmonic job: the gradient count,
/// which is the cost, and the statement that no constant was measured.
pub(crate) fn cost_unknown(modes: usize, atoms: usize, four_mode_quartic: bool) -> String {
    let gradients = force_field::gradient_evaluations(modes).unwrap_or(usize::MAX);
    let four_mode = if four_mode_quartic {
        format!(
            ", and 8·C(M,3) = {} more for the four-mode quartic constants",
            force_field::four_mode_evaluations(modes).unwrap_or(usize::MAX)
        )
    } else {
        String::new()
    };
    format!(
        "no timing model covers the anharmonic analysis: after the finite-difference Hessian \
         ({} gradients for {atoms} atoms) the quartic force field differences the analytic \
         gradient 2M² + 2M + 1 = {gradients} times for M = {modes} modes{four_mode}, each a \
         converged SCF at a displaced geometry, one after another; the perturbation theory, the VSCF, the \
         VCI and the qubit counts that follow are negligible beside them. The single-point \
         model does not apply and is not quoted",
        6 * atoms
    )
}

/// What the newer controls add to (or take from) the cost statement of
/// [`cost_unknown`]; empty when none is asked for.
pub(crate) fn cost_note(resolved: &Controls, atoms: usize) -> String {
    let mut note = String::new();
    let extended = &resolved.extended;
    if extended.wants_dipoles() {
        note.push_str(
            "; the dipole at every displaced geometry comes from the same SCF as its gradient",
        );
    }
    if extended.partition.is_some() {
        note.push_str(
            "; the mode partition evaluates only the primary stencil (1 + 4 N_P + 4 pairs with a \
             primary) and the auxiliaries' singles, fewer than the full count above",
        );
    }
    if let Some(selected) = extended.selected_vci.as_ref() {
        let _ = write!(
            note,
            "; selected VCI replaces the dense VCI, which neither runs nor is admitted against \
             its {} configuration ceiling: the selection keeps at most {} configurations, and \
             its sparse workspace (the selected space, the sparse Hamiltonian over it and the \
             perturbers of the second-order correction) depends on how many it keeps and is not \
             in the memory figure",
            vci::MAX_CONFIGURATIONS,
            selected.max_configurations
        );
    }
    if extended.hybrid.is_some() {
        note.push_str("; the hybrid level adds a lower-level Hessian (");
        note.push_str(&(6 * atoms).to_string());
        note.push_str(" gradients) and the force field is differenced at the lower level instead");
    }
    note
}

/// What a result says a method left out, in the method's own words.
fn omitted_text(term: OmittedTerm) -> &'static str {
    match term {
        OmittedTerm::VibrationalAngularMomentum => {
            "the vibrational angular momentum (Coriolis) coupling ½ Σ_αβ μ_αβ π_α π_β of the \
             Watson kinetic operator"
        }
        OmittedTerm::WatsonPseudopotential => "Watson's mass-dependent pseudopotential −⅛ Σ_α μ_αα",
        OmittedTerm::FourModeQuartic => {
            "quartic constants φ_ijkl with four distinct indices, which the gradient-difference \
             scheme determines only when engine.anharmonic.four_mode_quartic asks"
        }
        OmittedTerm::BeyondQuartic => "quintic and higher terms of the potential expansion",
        OmittedTerm::CurvilinearCoordinates => {
            "the curvature of the true internal coordinates: the expansion is in rectilinear \
             normal coordinates"
        }
    }
}

/// The constants a result lists, by the rule of [`LISTED_CONSTANTS`], and
/// the count of all of them.
fn listed<const N: usize>(
    terms: impl Iterator<Item = ([usize; N], f64)>,
) -> (Vec<ForceConstant>, usize) {
    let mut all: Vec<([usize; N], f64)> = terms.filter(|(_, value)| *value != 0.0).collect();
    let total = all.len();
    if total > LISTED_CONSTANTS {
        all.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
        all.truncate(LISTED_CONSTANTS);
        all.sort_by_key(|entry| entry.0);
    }
    (
        all.into_iter()
            .map(|(modes, value)| ForceConstant {
                modes: modes.to_vec(),
                value,
            })
            .collect(),
        total,
    )
}

fn force_field_info(field: &force_field::ForceField, four_mode: bool) -> ForceFieldInfo {
    let (cubic, cubic_count) = listed(field.constants.cubic_terms());
    let (quartic, quartic_count) = listed(field.constants.quartic_terms());
    let truncated = cubic_count > LISTED_CONSTANTS || quartic_count > LISTED_CONSTANTS;
    ForceFieldInfo {
        step: field.step,
        gradient_evaluations: field.evaluations,
        max_cartesian_gradient: field.max_cartesian_gradient,
        harmonic_residual: field.harmonic_residual,
        cubic_asymmetry: field.cubic_asymmetry,
        quartic_asymmetry: field.quartic_asymmetry,
        step_sensitivity: field.step_sensitivity,
        cubic_count,
        quartic_count,
        listed: if truncated {
            format!(
                "of each order with more than {LISTED_CONSTANTS}, the {LISTED_CONSTANTS} unique \
                 non-zero constants of largest magnitude; every constant of an order with no \
                 more"
            )
        } else {
            "every unique non-zero constant".to_owned()
        },
        cubic,
        quartic,
        omitted_four_mode_quartic: field.constants.omitted_four_mode_quartic(),
        four_mode_evaluations: four_mode.then(|| {
            force_field::four_mode_evaluations(field.constants.modes()).unwrap_or(usize::MAX)
        }),
    }
}

fn vpt2_info(found: &vpt2::Vpt2, threshold: f64) -> Vpt2Info {
    let modes = found.harmonic.len();
    Vpt2Info {
        anharmonic_constants: (0..modes)
            .map(|i| {
                (0..modes)
                    .map(|j| found.anharmonic_constants.get(i, j))
                    .collect()
            })
            .collect(),
        fundamentals: found.fundamentals.clone(),
        zero_point_energy: found.zero_point_energy,
        resonance_threshold: threshold,
        resonances: found
            .resonances
            .iter()
            .map(|resonance| ResonanceInfo {
                kind: kind_name(resonance.kind).to_owned(),
                modes: resonance.modes,
                detuning: resonance.detuning,
                force_constant: resonance.force_constant,
                two_level_error: resonance.two_level_error,
            })
            .collect(),
        resonant: found.resonant.clone(),
    }
}

fn kind_name(kind: vpt2::ResonanceKind) -> &'static str {
    match kind {
        vpt2::ResonanceKind::Overtone => "overtone",
        vpt2::ResonanceKind::Combination => "combination",
    }
}

fn gvpt2_info(found: &gvpt2::Gvpt2, settings: &gvpt2::Settings) -> Gvpt2Info {
    let modes = found.harmonic.len();
    let level = |level: &gvpt2::Level| Gvpt2Level {
        quanta: level.quanta.clone(),
        energy: level.energy,
        deperturbed: level.deperturbed,
        polyad: level.polyad.clone(),
        weights: level.weights.clone(),
    };
    Gvpt2Info {
        treatment: treatment_name(found.treatment).to_owned(),
        max_detuning: settings.max_detuning,
        two_level_threshold: settings.two_level_threshold,
        candidates: found
            .candidates
            .iter()
            .map(|candidate| Gvpt2Candidate {
                kind: kind_name(candidate.kind).to_owned(),
                modes: candidate.modes,
                detuning: candidate.detuning,
                force_constant: candidate.force_constant,
                coupling: candidate.coupling,
                two_level_error: candidate.two_level_error,
                treated: candidate.treated,
            })
            .collect(),
        anharmonic_constants: (0..modes)
            .map(|i| {
                (0..modes)
                    .map(|j| found.anharmonic_constants.get(i, j))
                    .collect()
            })
            .collect(),
        fundamentals: found.fundamentals.iter().map(level).collect(),
        zero_point_energy: found.zero_point_energy,
    }
}

fn vci_info(found: &vci::Vci) -> VciInfo {
    VciInfo {
        basis: match found.basis {
            vci::Basis::Harmonic => "harmonic",
            vci::Basis::VscfModals => "vscf_modals",
        }
        .to_owned(),
        configurations: found.configurations,
        states: found
            .states
            .iter()
            .map(|state| VciState {
                energy: state.energy,
                excitation: state.excitation,
                assignment: match state.assignment() {
                    vci::Assignment::Ground => "ground".to_owned(),
                    vci::Assignment::Fundamental { mode } => format!("fundamental {mode}"),
                    vci::Assignment::Overtone { mode, quanta } => {
                        format!("overtone {mode} x{quanta}")
                    }
                    vci::Assignment::Combination => "combination".to_owned(),
                },
                contributions: state
                    .contributions
                    .iter()
                    .map(|contribution| VciContribution {
                        occupation: contribution.occupation.clone(),
                        weight: contribution.weight,
                    })
                    .collect(),
            })
            .collect(),
        convergence: found
            .convergence
            .iter()
            .map(|level| VciLevel {
                max_total_quanta: level.max_total_quanta,
                configurations: level.configurations,
                energies: level.energies.clone(),
            })
            .collect(),
        last_change: found.last_change,
    }
}

fn encoding_info(encoded: &bosonic_resource::Encoded) -> BosonicEncodingInfo {
    BosonicEncodingInfo {
        encoding: match encoded.encoding {
            bosonic_resource::Encoding::Unary => "unary",
            bosonic_resource::Encoding::Binary => "binary",
        }
        .to_owned(),
        qubits: encoded.qubits,
        basis: match encoded.basis {
            bosonic_resource::Basis::Constructed => "constructed",
            bosonic_resource::Basis::UpperBound => "upper_bound",
        }
        .to_owned(),
        pauli_terms: encoded.pauli_terms,
        one_norm: encoded.one_norm,
        rotations_per_trotter_step: encoded.rotations_per_trotter_step,
        identity_coefficient: encoded.identity_coefficient,
        cancelled_terms: encoded.cancelled_terms,
    }
}

/// The largest Cartesian gradient component a job's geometry may carry: the
/// force field's own threshold, applied to one gradient before the Hessian
/// is paid for.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the residual and the way out.
pub(crate) fn admit_stationary(gradient: &[[f64; 3]]) -> Result<()> {
    let residual = gradient
        .iter()
        .flat_map(|atom| atom.iter())
        .fold(0.0_f64, |largest, component| largest.max(component.abs()));
    if residual.is_nan() || residual > force_field::DEFAULT_MAX_GRADIENT {
        return Err(QError::InvalidInput {
            field: "mol.geom".into(),
            message: format!(
                "the largest gradient component at this geometry is {residual:.3e} Eh/bohr, \
                 above the {:.1e} an anharmonic force field accepts: away from a stationary \
                 point the expansion has a linear term none of these methods carries. Optimize \
                 first (task.prop = \"optimize\") at this level and run the analysis at the \
                 structure it reports",
                force_field::DEFAULT_MAX_GRADIENT
            ),
        });
    }
    Ok(())
}

/// The anharmonic analysis of a job, on the normal modes of its Hessian.
///
/// `point` is the closure the force field is evaluated with: it rebuilds
/// everything that depends on the geometry and returns the energy and the
/// analytic gradient — and, when `engine.anharmonic.intensities` asked, the
/// SCF dipole of the same SCF (`None` otherwise). `low` is the lower level of
/// a hybrid force field, when `engine.anharmonic.hybrid` asked.
///
/// # Errors
/// Everything [`force_field::run`], [`vpt2::run`], [`vscf::run`],
/// [`vci::run`] and [`bosonic_resource::run`] return, unchanged — exactly
/// degenerate modes among them, which are refused before the force field is
/// computed — and those of the newer methods when asked.
#[allow(
    clippy::too_many_lines,
    reason = "the chain of methods and the block they fill read top to bottom"
)]
pub(crate) fn evaluate<F>(
    ctx: &Ctx,
    mol: &Molecule,
    vibrations: &Vibrations,
    hessian_step: f64,
    resolved: &Controls,
    point: F,
    low: Option<LowLevel<'_>>,
) -> Result<AnharmonicInfo>
where
    F: Fn(&Ctx, &Molecule) -> Result<Point> + Sync,
{
    let perturbation = vpt2::Settings {
        resonance_threshold: resolved.resonance_threshold,
    };
    // Exactly degenerate modes are the perturbation theory's refusal, and it
    // depends on the harmonic wavenumbers alone: asked of the harmonic field
    // now, it costs nothing, where after the force field it would cost
    // 2M² + 2M + 1 gradients.
    if vibrations.wavenumbers.iter().all(|w| *w > 0.0) {
        let harmonic = QuarticForceField::new(&vibrations.wavenumbers, &[], &[])?;
        vpt2::run(ctx, &harmonic, &perturbation)?;
    }
    let sourced = {
        let stage = ctx.stage("anharmonic/force_field");
        extended::force_field(
            stage.ctx(),
            mol,
            vibrations,
            &force_field::Settings {
                step: resolved.step,
                parallel: false,
                four_mode_quartic: resolved.four_mode_quartic,
                ..force_field::Settings::default()
            },
            resolved,
            &point,
            low,
        )?
    };
    let field = &sourced.field;
    let modes = field.constants.modes();
    let perturbative = vpt2::run(ctx, &field.constants, &perturbation)?;
    let resonant = resolved
        .gvpt2
        .map(|settings| gvpt2::run(ctx, &field.constants, &settings).map(|found| (found, settings)))
        .transpose()?;
    let levels = vec![resolved.levels; modes];
    let hamiltonian = watson::from_force_field(&field.constants, &levels)?;
    let ground = vec![0; modes];
    let mean_field = vscf::run(ctx, &hamiltonian, &ground, &vscf::Settings::default())?;
    // Selected VCI, when asked, replaces the dense VCI (`extended::post`).
    let variational = resolved
        .dense_vci()
        .then(|| vci::run(ctx, &hamiltonian, Some(&mean_field), &resolved.vci))
        .transpose()?;
    let resources =
        bosonic_resource::run(ctx, &hamiltonian, &bosonic_resource::Settings::default())?;
    let simulated = resolved
        .quantum
        .then(|| quantum::vibrational(ctx, &hamiltonian, resolved.levels))
        .transpose()?;
    let propagated = resolved
        .wavepacket
        .as_ref()
        .map(|wavepacket| quantum::wavepacket(ctx, &field.constants, wavepacket))
        .transpose()?;
    let post = extended::post(ctx, resolved, &field.constants, &sourced, &hamiltonian)?;

    let mut omitted: Vec<OmittedTerm> = field
        .omitted
        .iter()
        .chain(&perturbative.omitted)
        .chain(hamiltonian.omitted())
        .chain(variational.iter().flat_map(|found| &found.omitted))
        .chain(&resources.omitted)
        .chain(resonant.iter().flat_map(|(found, _)| &found.omitted))
        .chain(&post.omitted)
        .copied()
        .collect();
    omitted.sort();
    omitted.dedup();
    let encodings = match resolved.encodings {
        Encodings::Unary => vec![encoding_info(&resources.unary)],
        Encodings::Binary => vec![encoding_info(&resources.binary)],
        Encodings::Both => vec![
            encoding_info(&resources.unary),
            encoding_info(&resources.binary),
        ],
    };
    Ok(AnharmonicInfo {
        modes,
        harmonic: field.constants.harmonic().to_vec(),
        hessian_step,
        force_field: force_field_info(field, resolved.four_mode_quartic),
        omitted: omitted
            .into_iter()
            .map(|term| omitted_text(term).to_owned())
            .collect(),
        vpt2: vpt2_info(&perturbative, resolved.resonance_threshold),
        vscf: VscfInfo {
            energy: mean_field.energy,
            occupation: mean_field.occupation.clone(),
            iterations: mean_field.iterations,
            residual: mean_field.residual,
        },
        vci: variational.as_ref().map(vci_info),
        bosonic: BosonicResourceInfo {
            levels: resources.levels.clone(),
            coupling_terms: resources.coupling_terms.to_vec(),
            product_terms: resources.product_terms,
            encodings,
        },
        gvpt2: resonant
            .as_ref()
            .map(|(found, settings)| gvpt2_info(found, settings)),
        quantum: simulated,
        wavepacket: propagated,
        intensities: post.intensities,
        resonances: post.resonances,
        threshold_free: post.threshold_free,
        selected_vci: post.selected_vci,
        ensemble: post.ensemble,
        hybrid: sourced.hybrid.clone(),
        partition: post.partition,
    })
}

/// What the capabilities document says a caller can request of the
/// anharmonic analysis, assembled from the constants this module and the
/// methods themselves enforce.
pub(crate) fn capabilities() -> serde_json::Value {
    let variational = vci::Settings::default();
    serde_json::json!({
        "request": "task.prop = anharmonic, at a stationary geometry (it is not optimised)",
        "level": "Hartree-Fock or Kohn-Sham with an analytic gradient: RHF, UHF, ROHF over exact integrals, and every functional on a restricted closed-shell or unrestricted reference",
        "numerical_gradient": {"refused": true, "why": GRADIENT_HINT},
        "steps": [
            "finite-difference Hessian and normal modes (engine.hessian_step), as a frequencies job",
            "quartic force field by differences of the analytic gradient",
            "VPT2, and beside it GVPT2 when engine.anharmonic.gvpt2 asks", "Watson Hamiltonian, ground-state VSCF, VCI in its modals",
            "qubit cost of that Hamiltonian"
        ],
        "gradients": "2M^2 + 2M + 1 for M modes, after the 6N of the Hessian; evaluated one after another",
        "max_modes": anharmonic::MAX_MODES,
        "controls": {
            "block": "engine.anharmonic",
            "written_back": "every member, resolved",
            "step": {"default": force_field::DEFAULT_STEP, "min": force_field::MIN_STEP, "max": force_field::MAX_STEP, "unit": "dimensionless normal coordinate"},
            "levels": {"default": DEFAULT_LEVELS, "min": watson::MIN_LEVELS, "max": watson::MAX_LEVELS},
            "vci": {
                "max_total_quanta": variational.max_total_quanta,
                "max_excited_modes": "unrestricted when absent",
                "states": variational.states,
                "convergence_levels": "the method's default, shortened to max_total_quanta + 1; not settable",
                "max_configurations": vci::MAX_CONFIGURATIONS
            },
            "resonance_threshold_cm1": vpt2::DEFAULT_RESONANCE_THRESHOLD,
            "encoding": ENCODINGS.map(|(name, _)| name),
            "encoding_default": "both",
            "four_mode_quartic": {
                "default": false,
                "max_modes": force_field::MAX_FOUR_MODE_MODES,
                "gradients": "8·C(M,3) beyond 2M^2 + 2M + 1",
                "identity": "written into the canonical document only when true"
            },
            "gvpt2": {
                "treatments": TREATMENTS.map(|(name, _)| name),
                "default_treatment": treatment_name(gvpt2::Settings::default().treatment),
                "max_detuning_cm1": gvpt2::DEFAULT_MAX_DETUNING,
                "two_level_threshold_cm1": gvpt2::DEFAULT_TWO_LEVEL_THRESHOLD,
                "max_polyad": gvpt2::MAX_POLYAD,
                "result": "anharmonic.gvpt2 beside anharmonic.vpt2: the candidates in the window, the deperturbed constants and each fundamental with its polyad and weights",
                "not_treated": "Darling-Dennison resonances and second-order polyad couplings: engine.anharmonic.resonances treats them",
                "identity": "absent unless asked; when asked every member is written back"
            }
        },
        "stationarity": {
            "max_gradient_hartree_per_bohr": force_field::DEFAULT_MAX_GRADIENT,
            "checked": "on one gradient before the Hessian, and again by the force field",
            "max_harmonic_residual_cm1": force_field::DEFAULT_MAX_HARMONIC_RESIDUAL
        },
        "result": {
            "block": "anharmonic",
            "units": "cm^-1; constants in dimensionless rectilinear normal coordinates",
            "force_constants_listed": LISTED_CONSTANTS,
            "force_constants_rule": "every unique non-zero constant of an order with no more than that many; otherwise that many of largest magnitude, with the counts of all",
            "omitted": "stated on every result in the methods' own words: the Coriolis coupling, the Watson pseudopotential, four-mode quartic constants, terms beyond quartic, the curvature of internal coordinates",
            "bosonic": "qubits, Pauli terms, one-norm and rotations per Trotter step for each encoding, each marked constructed or upper_bound; a count for the vibrational problem, separate from the electronic resource block",
            "frequencies_block": "absent: the harmonic wavenumbers are in the block; harmonic thermochemistry, infrared and Raman intensities belong to a frequencies job"
        },
        "unsupported": [
            "a level with no analytic gradient (MP2, coupled cluster, multireference, fitted ROHF), ROKS, or task.step",
            "linear polyatomic molecules", "exactly degenerate modes (symmetric and spherical tops)",
            "a non-stationary geometry", "a single atom", "a basis-set ladder",
            "cells, retained interactions, ECP and X2C routes",
            "engine.thermo, engine.ir_step, engine.raman_step, engine.hessian_response",
            "vibronic (Duschinsky/Franck-Condon) factors between two states: the library has them, no job does"
        ],
        "plan": {
            "memory": "one gradient's storage plus the force field's tables and the VCI matrix",
            "cost": "explicit not_yet with the gradient count"
        },
        "quantum_steps": quantum::capabilities(),
        "extended": extended::capabilities(),
        "external_runtime_required": false,
        "certified_error_bound": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(body: &str) -> JobSpec {
        JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"}},{body}}}"#
        ))
        .expect("spec")
    }

    #[test]
    fn the_controls_resolve_to_the_methods_defaults_and_are_written_back() {
        let resolved = controls(&spec(r#""task":{"prop":"anharmonic"}"#)).expect("controls");
        assert_eq!(resolved.step.to_bits(), force_field::DEFAULT_STEP.to_bits());
        assert_eq!(resolved.levels, DEFAULT_LEVELS);
        assert_eq!(
            resolved.vci.max_total_quanta,
            vci::Settings::default().max_total_quanta
        );
        assert_eq!(resolved.encodings, Encodings::Both);
        let block = canonical_block(&resolved);
        assert_eq!(block.step, Some(force_field::DEFAULT_STEP));
        assert_eq!(block.levels, Some(8));
        assert_eq!(block.encoding.as_deref(), Some("both"));
        let limits = block.vci.as_ref().expect("vci");
        assert_eq!(limits.max_excited_modes, None, "unrestricted is left out");
        // Written out, the defaults are the same controls.
        let mut explicit = spec(r#""task":{"prop":"anharmonic"}"#);
        explicit.engine.anharmonic = Some(block);
        assert_eq!(controls(&explicit).expect("controls"), resolved);
        // A low limit shortens the convergence sequence instead of failing.
        let low = controls(&spec(
            r#""task":{"prop":"anharmonic"},"engine":{"anharmonic":{"vci":{"max_total_quanta":1}}}"#,
        ))
        .expect("controls");
        assert_eq!(low.vci.convergence_levels, 2);
    }

    #[test]
    fn values_out_of_range_and_a_misplaced_block_are_refused_by_field() {
        for (block, field) in [
            (r#"{"step":1.0}"#, "engine.anharmonic.step"),
            (r#"{"step":1e-6}"#, "engine.anharmonic.step"),
            (r#"{"levels":1}"#, "engine.anharmonic.levels"),
            (r#"{"levels":999}"#, "engine.anharmonic.levels"),
            (r#"{"vci":{"states":0}}"#, "engine.anharmonic.vci.states"),
            (
                r#"{"resonance_threshold":-1.0}"#,
                "engine.anharmonic.resonance_threshold",
            ),
            (r#"{"encoding":"gray"}"#, "engine.anharmonic.encoding"),
        ] {
            let job = spec(&format!(
                r#""task":{{"prop":"anharmonic"}},"engine":{{"anharmonic":{block}}}"#
            ));
            let error = validate_request(&job).expect_err(field);
            assert_eq!(error.code(), "INVALID_INPUT", "{field}: {error}");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
        let misplaced = spec(r#""engine":{"anharmonic":{"levels":6}}"#);
        let error = validate_request(&misplaced).expect_err("misplaced");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("task.prop is \"energy\""),
            "{error}"
        );
    }

    #[test]
    fn a_numerical_gradient_is_refused_by_name() {
        for (body, names) in [
            (
                r#""task":{"prop":"anharmonic"},"method":{"method":"MP2"}"#,
                "from a numerical gradient (MP2)",
            ),
            (
                r#""task":{"prop":"anharmonic","step":0.005}"#,
                "task.step set",
            ),
        ] {
            let error = validate_request(&spec(body)).expect_err(names);
            assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
            let text = error.to_string();
            assert!(text.contains(names), "{text}");
            assert!(
                text.contains("finite differences of finite differences"),
                "{text}"
            );
        }
        validate_request(&spec(r#""task":{"prop":"anharmonic"}"#)).expect("RHF has one");
    }

    #[test]
    fn the_geometry_decides_the_mode_count_and_refuses_what_has_none() {
        let molecule = |geom: &str| {
            let format = qemicore_mol::io::Format::classify(geom).expect("format");
            qemicore_mol::io::parse(geom, format, 0, 1).expect("molecule")
        };
        assert_eq!(
            admit_geometry(&molecule(
                "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692"
            ))
            .expect("water"),
            3
        );
        assert_eq!(
            admit_geometry(&molecule("H 0 0 0\nH 0 0 0.74")).expect("H2"),
            1
        );
        let linear = admit_geometry(&molecule("O 0 0 1.16\nC 0 0 0\nO 0 0 -1.16"))
            .expect_err("carbon dioxide");
        assert_eq!(linear.code(), "UNSUPPORTED");
        assert!(linear.to_string().contains("linear polyatomic"), "{linear}");
        assert_eq!(
            force_field::gradient_evaluations(3),
            Some(25),
            "the count a plan states"
        );
        let text = cost_unknown(3, 3, false);
        assert!(text.contains("2M² + 2M + 1 = 25"), "{text}");
        assert!(text.contains("18 gradients for 3 atoms"), "{text}");
    }
}
