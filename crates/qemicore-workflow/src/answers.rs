//! Answer jobs: `task.prop = "rate"`, `"equilibrium"`, `"pka"` and `"redox"`
//! ("answers, not energies").
//!
//! The relations themselves live in [`qemicore_opt::answers`], each with its
//! own card, and the interval arithmetic in [`qemicore_uq::propagate`]. This
//! module is the job layer's side of them: which requests name an answer,
//! what such a request may carry, and how the thermochemistry in its
//! `answer` block becomes the block a result carries.
//!
//! # What an answer job is
//!
//! Post-processing, with one exception named below. It reads no store, and
//! without `answer.computed` it runs no electronic structure: every
//! species is a record of numbers in the job document — an electronic energy,
//! the thermal corrections a frequency job reported for it, the conditions
//! they hold at, and the error terms on its free energy. That is what the
//! relations take, and it is what makes the job's run id a hash of the
//! numbers the answer was computed from: two answers with one id were
//! computed from the same thermochemistry, whatever a store held when either
//! ran. [`species_from_result`] fills a record from a stored frequency
//! result, and `qemicore answer-species` is that function at the command
//! line; the record keeps the run id it came from as provenance.
//!
//! # Species given as structures
//!
//! A pka or redox job may give species in `answer.computed` as a structure
//! and a level instead: each is optimised, its frequencies computed and its
//! solvation free energy taken from a continuum single point
//! (`answer.solvation_model`), all as ordinary jobs ([`computed`]), and the
//! record those jobs give is evaluated exactly as a supplied one. The run id
//! is then a hash of the structures, levels and model it was computed from.
//! An equilibrium job may give its species so too, in the gas phase: an
//! optimisation and a frequencies job each.
//!
//! With `answer.climb` such a job climbs the contract to its target
//! (`climb`): species re-run as single points at their share of the
//! tolerance, the relation evaluated again. A continuum refuses the
//! contract, so a pka or redox job asking to climb is refused by name.
//!
//! # Named references
//!
//! `answer.proton_reference` and `answer.electrode_reference` name a cited
//! proton solvation free energy and absolute hydrogen-electrode potential
//! ([`qemicore_opt::answers::references`]), each with its literature range
//! as an error term. The canonical document carries the numbers, so a named
//! reference and the same numbers written out are one job.
//!
//! # Targets in the answer's units
//!
//! `task.target` is resolved to a tolerance on the governing free energy and
//! compared with the budget, as before, and set against the contract's
//! ladder rung by rung ([`ladder`]), every rung kept, with a typed verdict.
//! A temperature named in the target is accepted within
//! [`target::TEMPERATURE_MATCH_KELVIN`] of the answer's, and the result says
//! so.
//!
//! # Whose error is whose
//!
//! Each error term becomes one [`Source`], and sources that carry one id are
//! displaced by the same deviation, on whatever species they sit: an
//! identical method error on both sides of a difference cancels exactly and
//! one on the same side adds coherently. A term's id is the one the document
//! gives it; without one it is the species' own, unless its kind is listed in
//! `answer.error_sharing`, in which case every species' term of that kind is
//! one source. Whether two species really share a source is a scientific
//! statement, and it is the caller's: nothing here infers it. Solvation terms
//! are kept apart from gas-phase ones of the same kind.
//!
//! # What is refused
//!
//! Everything an answer job does not read — a structure, a level of theory,
//! engine settings, any other task member — by name, in
//! `validate_request`, which every entry point calls; the `answer` block
//! on any other property; a species the relation needs and the block lacks,
//! one it has no place for, and a member of another relation. Records at
//! different temperatures, inconsistent records and a target in the wrong
//! units are the relations' own refusals and pass through unchanged.

use std::collections::BTreeMap;
use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::{Budget, Combination, TermKind};
use qemicore_common::schema::job::{
    AnswerElectrodeSpec, AnswerProtonSpec, AnswerSolvationSpec, AnswerSpec, AnswerSpeciesSpec,
    AnswerTermSpec, AnswerValueSpec, JobSpec, MethodSpec, TaskSpec,
};
use qemicore_common::schema::plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument};
use qemicore_common::schema::result::{
    AnswerAcidity, AnswerContribution, AnswerEquilibrium, AnswerInfo, AnswerRate, AnswerRedox,
    AnswerRequirement, AnswerSpecies, AnswerTarget, AnswerValue, CalcResult, PlanInfo, Status,
};
use qemicore_common::{QError, Result};
use qemicore_opt::answers::solution::{Solvated, Solvation, SolvationConvention};
use qemicore_opt::answers::transmission as transmission_rate;
use qemicore_opt::answers::{
    StandardState, State, acidity, equilibrium, redox, references, target, tst, tunnelling,
};
use qemicore_uq::propagate::{Propagated, Quantity, Route, Source};

use crate::plan::PLAN_SCHEMA;

mod climb;
pub mod cluster;
pub mod computed;
pub mod ladder;
mod transmission;

/// The properties this module answers to.
pub const PROPERTIES: [&str; 4] = ["rate", "equilibrium", "pka", "redox"];

/// The engine name an answer result carries.
pub const ENGINE: &str = "native-answers";

/// Largest number of species one answer job accepts.
///
/// A ceiling on the document, not on the arithmetic: the relations take a
/// handful of species, and a block of thousands is a mistake to be told
/// about, not a calculation to be admitted.
pub const MAX_SPECIES: usize = 64;

/// The warning raised when the budget does not meet `task.target`.
pub const TARGET_WARNING: &str = "ANSWER_TARGET_NOT_MET";

/// The stage every answer warning is raised in.
const STAGE: &str = "answer";

/// What an answer job reads, as its refusals and the capabilities document
/// state it.
const READS: &str = "an answer job evaluates a relation over the thermochemistry in its \
    `answer` block and runs no electronic structure: it reads `answer`, `task.prop`, \
    `task.target`, `task.intent` and `task.experiment`, and nothing else, and a setting \
    accepted and discarded is not offered. Compute each species with its own frequencies job \
    and fill the block from the stored results (`qemicore answer-species`)";

/// Which relation a job asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A rate constant by transition-state theory.
    Rate,
    /// An equilibrium constant.
    Equilibrium,
    /// A pKa by a thermodynamic cycle.
    Pka,
    /// A reduction potential against a reference electrode.
    Redox,
}

impl Kind {
    const ALL: [Self; 4] = [Self::Rate, Self::Equilibrium, Self::Pka, Self::Redox];

    /// The property that names it.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Rate => PROPERTIES[0],
            Self::Equilibrium => PROPERTIES[1],
            Self::Pka => PROPERTIES[2],
            Self::Redox => PROPERTIES[3],
        }
    }

    /// The roles a species may have in it; empty for an equilibrium, whose
    /// species carry coefficients instead.
    const fn roles(self) -> &'static [&'static str] {
        match self {
            Self::Rate => &["reactant", "saddle", "product"],
            Self::Equilibrium => &[],
            Self::Pka => &["acid", "base", "reference_acid", "reference_base"],
            Self::Redox => &["oxidized", "reduced"],
        }
    }
}

/// The relation a job names, if it names one.
pub(crate) fn requested(spec: &JobSpec) -> Option<Kind> {
    Kind::ALL
        .into_iter()
        .find(|kind| spec.task.prop == kind.label())
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn refuse(what: String) -> QError {
    QError::Unsupported {
        what,
        hint: Some(READS.to_owned()),
    }
}

/// The door every request goes through before it is routed.
///
/// A job that names an answer is refused here for everything such a job does
/// not read and for a block its relation cannot be evaluated from. A job that
/// names none passes untouched unless it carries the `answer` block.
///
/// # Errors
/// Returns [`QError::Unsupported`] naming the part of the request an answer
/// job does not read, and [`QError::InvalidInput`] naming the field for a
/// misplaced or malformed block.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(kind) = requested(spec) else {
        if spec.answer.is_some() {
            return Err(invalid(
                "answer",
                format!(
                    "the answer block is read by task.prop = {}; task.prop is {:?}, which reads \
                     none of it. Drop the block, or name one of those",
                    PROPERTIES.join(", "),
                    spec.task.prop
                ),
            ));
        }
        return Ok(());
    };
    refuse_what_is_not_read(spec, kind)?;
    controls(spec, kind).map(|_| ())
}

/// Everything in the document an answer job has no use for.
fn refuse_what_is_not_read(spec: &JobSpec, kind: Kind) -> Result<()> {
    let name = kind.label();
    let read = TaskSpec {
        prop: TaskSpec::default().prop,
        target: None,
        intent: None,
        experiment: None,
        ..spec.task.clone()
    };
    let unread = [
        ("a structure (mol.geom)", !spec.mol.geom.trim().is_empty()),
        (
            "mol.charge, mol.mult or mol.format",
            spec.mol.charge != 0 || spec.mol.mult != 1 || spec.mol.format.is_some(),
        ),
        ("a cell", spec.cell.is_some()),
        ("a second structure (product)", spec.product.is_some()),
        ("embedding charges", spec.embedding.is_some()),
        (
            "a level of theory (method)",
            spec.method != MethodSpec::default(),
        ),
        ("engine settings (engine)", !spec.engine.is_empty()),
        ("params", !spec.params.is_empty()),
        (
            "a task member other than prop, target, intent and experiment",
            read != TaskSpec::default(),
        ),
    ];
    match unread.iter().find(|(_, set)| *set) {
        None => Ok(()),
        Some((what, _)) => Err(refuse(format!(
            "{what} on an answer job (task.prop = {name:?})"
        ))),
    }
}

/// The spellings of [`tst::Tunnelling`].
const TUNNELLING: [(&str, tst::Tunnelling); 3] = [
    ("none", tst::Tunnelling::None),
    ("wigner", tst::Tunnelling::Wigner),
    ("eckart", tst::Tunnelling::Eckart),
];

/// The spellings of [`redox::ElectronConvention`].
const ELECTRON: [(&str, redox::ElectronConvention); 3] = [
    ("ion", redox::ElectronConvention::Ion),
    ("boltzmann", redox::ElectronConvention::Boltzmann),
    ("fermi-dirac", redox::ElectronConvention::FermiDirac),
];

/// The spellings of [`Combination`], which are its serialized ones.
const COMBINATION: [(&str, Combination); 3] = [
    ("linear", Combination::Linear),
    ("quadrature", Combination::Quadrature),
    ("worst_case", Combination::WorstCase),
];

fn name_of<T: Copy + PartialEq>(table: &[(&'static str, T)], value: T) -> &'static str {
    table
        .iter()
        .find(|(_, candidate)| *candidate == value)
        .map_or("", |(name, _)| *name)
}

fn spelled<T: Copy>(field: &str, given: &str, table: &[(&'static str, T)]) -> Result<T> {
    table
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(given))
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid(
                field,
                format!(
                    "expected one of {}; got {given:?}",
                    table
                        .iter()
                        .map(|(name, _)| *name)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })
}

/// The serialized spelling of a term kind: `method`, `basis`, …
fn kind_tag(kind: TermKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{kind:?}"))
}

/// The controls an answer job runs with: the relation's own defaults with
/// whatever the block set written over them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Controls {
    /// The relation.
    kind: Kind,
    /// The rule combining distinct error sources.
    combination: Combination,
    /// Term kinds that are one source across every species, in tag order.
    sharing: Vec<TermKind>,
    /// `rate`: the tunnelling correction.
    tunnelling: tst::Tunnelling,
    /// `redox`: how the electron's free energy is counted.
    electron: Option<redox::ElectronConvention>,
    /// `task.target`, parsed.
    target: Option<target::Target>,
}

/// The members of the block that belong to one relation, and whether each is
/// set.
fn members(block: &AnswerSpec) -> [(&'static str, bool, Kind); 10] {
    [
        (
            "proton_reference",
            block.proton_reference.is_some(),
            Kind::Pka,
        ),
        (
            "electrode_reference",
            block.electrode_reference.is_some(),
            Kind::Redox,
        ),
        ("molecularity", block.molecularity.is_some(), Kind::Rate),
        ("tunnelling", block.tunnelling.is_some(), Kind::Rate),
        (
            "path_degeneracy",
            block.path_degeneracy.is_some(),
            Kind::Rate,
        ),
        ("proton", block.proton.is_some(), Kind::Pka),
        ("reference_pka", block.reference_pka.is_some(), Kind::Pka),
        ("electrons", block.electrons.is_some(), Kind::Redox),
        (
            "electron_convention",
            block.electron_convention.is_some(),
            Kind::Redox,
        ),
        (
            "reference_electrode",
            block.reference_electrode.is_some(),
            Kind::Redox,
        ),
    ]
}

/// How many species have `role`.
fn count(block: &AnswerSpec, role: &str) -> usize {
    block
        .species
        .iter()
        .filter(|species| species.role.as_deref() == Some(role))
        .count()
        + block
            .computed
            .iter()
            .filter(|entry| entry.role == role)
            .count()
}

/// One record against what its relation lets a species carry.
fn admit_record(species: &AnswerSpeciesSpec, kind: Kind) -> Result<()> {
    let name = kind.label();
    let field = format!("answer.species.{}", species.label);
    if species.label.trim().is_empty() {
        return Err(invalid(
            "answer.species",
            "every species needs a non-empty label, unique within the job".into(),
        ));
    }
    match (kind, species.role.as_deref(), species.coefficient) {
        (Kind::Equilibrium, None, Some(_)) => {}
        (Kind::Equilibrium, _, _) => {
            return Err(invalid(
                &field,
                "a species of an equilibrium carries a stoichiometric `coefficient` \
                 (negative for a reactant, positive for a product) and no `role`"
                    .into(),
            ));
        }
        (_, Some(role), None) if kind.roles().contains(&role) => {}
        (_, role, _) => {
            return Err(invalid(
                &field,
                format!(
                    "a species of a {name} job carries a `role`, one of {}, and no \
                     `coefficient`; got role {role:?}",
                    kind.roles().join(", ")
                ),
            ));
        }
    }
    let saddle = species.role.as_deref() == Some("saddle");
    if species.imaginary_wavenumber.is_some() != saddle {
        return Err(invalid(
            &field,
            "`imaginary_wavenumber` belongs to the saddle of a rate job, which must carry \
             it (in cm^-1, negative), and to no other species"
                .into(),
        ));
    }
    if !species.imaginary_wavenumber_terms.is_empty() && !saddle {
        return Err(invalid(
            &field,
            "`imaginary_wavenumber_terms` are error terms on the saddle's imaginary \
             wavenumber and belong to the saddle of a rate job alone"
                .into(),
        ));
    }
    let solvated = matches!(kind, Kind::Pka | Kind::Redox);
    if species.solvation.is_some() != solvated {
        return Err(invalid(
            &field,
            format!(
                "`solvation` is the species' free energy of solvation: every species of a \
                 pka or redox job carries one and no species of a rate or equilibrium job \
                 does; this is a {name} job"
            ),
        ));
    }
    Ok(())
}

/// The species of a relation, by role, counted against what it needs.
fn admit_species(block: &AnswerSpec, kind: Kind) -> Result<()> {
    let name = kind.label();
    let total = block.species.len() + block.computed.len();
    if total == 0 || total > MAX_SPECIES {
        return Err(invalid(
            "answer.species",
            format!(
                "a {name} job needs between 1 and {MAX_SPECIES} species, supplied and computed \
                 together; got {total}"
            ),
        ));
    }
    for species in &block.species {
        admit_record(species, kind)?;
    }
    let need = |role: &str, wanted: usize| {
        let found = count(block, role);
        if found == wanted {
            Ok(())
        } else {
            Err(invalid(
                "answer.species",
                format!(
                    "a {name} job needs exactly {wanted} species of role {role:?}; found {found}"
                ),
            ))
        }
    };
    match kind {
        Kind::Rate => {
            need("saddle", 1)?;
            if count(block, "reactant") == 0 {
                return Err(invalid(
                    "answer.species",
                    "a rate job needs at least one species of role \"reactant\"; found 0".into(),
                ));
            }
        }
        Kind::Equilibrium => {}
        Kind::Pka => {
            need("acid", 1)?;
            need("base", 1)?;
            let relative = block.reference_pka.is_some();
            match (block.proton.is_some(), relative) {
                (true, false) | (false, true) => {}
                _ => {
                    return Err(invalid(
                        "answer",
                        "a pka job names one cycle: `proton` (the direct cycle, with the \
                         proton's gas-phase pressure and solvation free energy) or \
                         `reference_pka` with species of role reference_acid and \
                         reference_base (the relative cycle), not both and not neither"
                            .into(),
                    ));
                }
            }
            need("reference_acid", usize::from(relative))?;
            need("reference_base", usize::from(relative))?;
        }
        Kind::Redox => {
            need("oxidized", 1)?;
            need("reduced", 1)?;
        }
    }
    Ok(())
}

/// The controls that belong to one relation: a rate's molecularity,
/// tunnelling and path degeneracy, and a potential's electron count,
/// convention and reference electrode.
fn relation_controls(block: &AnswerSpec, kind: Kind, resolved: &mut Controls) -> Result<()> {
    match kind {
        Kind::Rate => {
            let molecularity = block.molecularity.ok_or_else(|| {
                invalid(
                    "answer.molecularity",
                    "a rate job states its molecularity, 1, 2 or 3, so that a missing reactant \
                     record is a refusal and not a unimolecular rate"
                        .into(),
                )
            })?;
            let reactants = count(block, "reactant");
            if !(1..=3).contains(&molecularity) || molecularity as usize != reactants {
                return Err(invalid(
                    "answer.molecularity",
                    format!(
                        "molecularity {molecularity} with {reactants} reactant record{}: \
                         transition-state theory is offered for 1, 2 or 3, and the count of \
                         reactant records must equal it (two records with distinct labels for \
                         A + A)",
                        if reactants == 1 { "" } else { "s" }
                    ),
                ));
            }
            if let Some(given) = block.tunnelling.as_deref() {
                resolved.tunnelling = spelled("answer.tunnelling", given, &TUNNELLING)?;
            }
            if let Some(degeneracy) = block.path_degeneracy
                && !(degeneracy.is_finite() && degeneracy > 0.0)
            {
                return Err(invalid(
                    "answer.path_degeneracy",
                    format!("expected a positive finite number; got {degeneracy:e}"),
                ));
            }
        }
        Kind::Equilibrium | Kind::Pka => {}
        Kind::Redox => {
            for (member, set) in [
                ("electrons", block.electrons.is_some()),
                ("electron_convention", block.electron_convention.is_some()),
                ("reference_electrode", block.reference_electrode.is_some()),
            ] {
                if !set {
                    return Err(invalid(
                        &format!("answer.{member}"),
                        format!(
                            "a redox job states `{member}`: the electrons transferred, how the \
                             electron's free energy is counted (ion, boltzmann or fermi-dirac) \
                             and the reference electrode with its absolute potential are all \
                             required, and none has a default"
                        ),
                    ));
                }
            }
            let given = block.electron_convention.as_deref().unwrap_or_default();
            resolved.electron = Some(spelled("answer.electron_convention", given, &ELECTRON)?);
        }
    }
    Ok(())
}

/// Resolve the block for `kind`: every control against its default, and a
/// refusal for a member of another relation or a species out of place.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the member.
pub(crate) fn controls(spec: &JobSpec, kind: Kind) -> Result<Controls> {
    let name = kind.label();
    let block = spec.answer.as_ref().ok_or_else(|| {
        invalid(
            "answer",
            format!(
                "task.prop = {name:?} evaluates a relation over supplied thermochemistry and \
                 the job carries none: add an `answer` block with one record per species \
                 (`qemicore answer-species` fills a record from a stored frequency result)"
            ),
        )
    })?;
    for (member, set, owner) in members(block) {
        if set && owner != kind {
            return Err(invalid(
                &format!("answer.{member}"),
                format!(
                    "`{member}` is a control of a {} job; a {name} job does not read it, and \
                     a setting accepted and discarded is not offered. Drop it",
                    owner.label()
                ),
            ));
        }
    }
    let block = &expand(block)?;
    computed::admit(block, kind)?;
    climb::admit(spec, block, kind)?;
    admit_species(block, kind)?;
    let combination = match block.combination.as_deref() {
        Some(given) => spelled("answer.combination", given, &COMBINATION)?,
        None => Combination::default(),
    };
    let mut sharing: Vec<(String, TermKind)> = Vec::new();
    for given in &block.error_sharing {
        let kind: TermKind = serde_json::from_value(serde_json::Value::String(
            given.to_ascii_lowercase(),
        ))
        .map_err(|_| {
            invalid(
                "answer.error_sharing",
                format!(
                    "expected error-term kinds (method, basis, numeric, factorization, …); got \
                     {given:?}"
                ),
            )
        })?;
        sharing.push((kind_tag(kind), kind));
    }
    sharing.sort_by(|a, b| a.0.cmp(&b.0));
    sharing.dedup_by(|a, b| a.0 == b.0);
    let mut resolved = Controls {
        kind,
        combination,
        sharing: sharing.into_iter().map(|(_, kind)| kind).collect(),
        tunnelling: tst::Tunnelling::None,
        electron: None,
        target: spec.task.target.as_deref().map(target::parse).transpose()?,
    };
    relation_controls(block, kind, &mut resolved)?;
    Ok(resolved)
}

/// The block with its named references written out as the numbers they
/// stand for, and its computed entries' conditions resolved.
///
/// # Errors
/// [`QError::InvalidInput`] for a reference named beside the value it would
/// replace, and for a name the table does not hold.
fn expand(block: &AnswerSpec) -> Result<AnswerSpec> {
    let mut expanded = block.clone();
    if let Some(name) = expanded.proton_reference.take() {
        if expanded.proton.is_some() {
            return Err(invalid(
                "answer.proton_reference",
                "the proton is given twice: as `proton` and as a named reference. Keep one".into(),
            ));
        }
        let reference = references::proton(&name)?;
        expanded.proton = Some(AnswerProtonSpec {
            pressure: reference.gas_pressure,
            solvation: AnswerSolvationSpec {
                free_energy: reference.solvation_free_energy,
                convention: "fixed_concentration".into(),
                pressure: None,
                molarity: None,
                terms: vec![AnswerTermSpec {
                    id: Some(format!(
                        "{}proton-solvation/{}",
                        ladder::REFERENCE_PREFIX,
                        reference.name
                    )),
                    term: reference.term,
                    effect: None,
                }],
                omitted: Vec::new(),
            },
        });
    }
    if let Some(name) = expanded.electrode_reference.take() {
        if expanded.reference_electrode.is_some() {
            return Err(invalid(
                "answer.electrode_reference",
                "the reference electrode is given twice: as `reference_electrode` and as a \
                 named reference. Keep one"
                    .into(),
            ));
        }
        let reference = references::electrode(&name)?;
        expanded.reference_electrode = Some(AnswerElectrodeSpec {
            label: reference.label.to_owned(),
            absolute_potential: AnswerValueSpec {
                value: reference.absolute_potential,
                terms: vec![AnswerTermSpec {
                    id: Some(format!(
                        "{}electrode/{}",
                        ladder::REFERENCE_PREFIX,
                        reference.name
                    )),
                    term: reference.term,
                    effect: None,
                }],
                omitted: Vec::new(),
            },
            convention: name_of(&ELECTRON, reference.convention).to_owned(),
        });
    }
    computed::canonicalise(&mut expanded);
    Ok(expanded)
}

/// The block the canonical document carries: every control the relation
/// reads, resolved, with spellings normalised — so a default spelled out and
/// a default left out are one job. The species are the caller's numbers and
/// are kept as given, in their order.
fn canonical_block(block: &AnswerSpec, resolved: &Controls) -> AnswerSpec {
    let mut canonical = block.clone();
    canonical.combination = Some(name_of(&COMBINATION, resolved.combination).to_owned());
    canonical.error_sharing = resolved
        .sharing
        .iter()
        .map(|kind| kind_tag(*kind))
        .collect();
    if resolved.kind == Kind::Rate {
        canonical.tunnelling = Some(name_of(&TUNNELLING, resolved.tunnelling).to_owned());
    }
    if let Some(convention) = resolved.electron {
        canonical.electron_convention = Some(name_of(&ELECTRON, convention).to_owned());
    }
    canonical
}

/// The identity-bearing document of an answer job.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    let kind = requested(spec).ok_or_else(|| QError::Internal {
        location: "answers::canonical".into(),
        message: "a job that names no answer was routed to the answer path".into(),
    })?;
    validate_request(spec)?;
    let resolved = controls(spec, kind)?;
    let mut canonical = spec.clone();
    canonical.answer = spec
        .answer
        .as_ref()
        .map(|block| expand(block).map(|block| canonical_block(&block, &resolved)))
        .transpose()?;
    Ok(canonical)
}

/// The error sources of one quantity, with the identity that decides what
/// each is coherent with: the document's, or the owner's own, or — for a
/// kind listed in `answer.error_sharing` — the kind's.
fn sources(
    owner: &str,
    prefix: &str,
    terms: &[AnswerTermSpec],
    sharing: &[TermKind],
) -> Result<Vec<Source>> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    terms
        .iter()
        .map(|entry| {
            let id = match entry.id.as_deref() {
                Some(id) if id.trim().is_empty() => {
                    return Err(invalid(
                        &format!("answer.species.{owner}"),
                        "an error term's `id` is empty; drop it for the default identity".into(),
                    ));
                }
                Some(id) => id.to_owned(),
                None => {
                    let tag = kind_tag(entry.term.kind);
                    let base = if sharing.contains(&entry.term.kind) {
                        format!("{prefix}{tag}")
                    } else {
                        format!("{owner}/{prefix}{tag}")
                    };
                    let occurrence = seen.entry(base.clone()).or_insert(0);
                    *occurrence += 1;
                    if *occurrence == 1 {
                        base
                    } else {
                        format!("{base}#{occurrence}")
                    }
                }
            };
            match entry.effect {
                None => Ok(Source::from_term(id, &entry.term)),
                Some(effect) => {
                    let reach = effect.abs();
                    let close = |side: f64| (side - reach).abs() <= 1e-12 * reach.max(1e-300);
                    if !(effect.is_finite() && close(entry.term.plus) && close(entry.term.minus)) {
                        return Err(invalid(
                            &format!("answer.species.{owner}"),
                            format!(
                                "a signed term's `effect` ({effect}) must be finite with the \
                                 magnitude of its `plus` ({}) and `minus` ({})",
                                entry.term.plus, entry.term.minus
                            ),
                        ));
                    }
                    let mut source = Source::from_term(id, &entry.term);
                    source.at_upper = effect;
                    source.at_lower = -effect;
                    Ok(source)
                }
            }
        })
        .collect()
}

/// The record a relation takes for one species.
fn state(species: &AnswerSpeciesSpec, sharing: &[TermKind]) -> Result<State> {
    let standard_state = match (species.pressure, species.molarity) {
        (Some(pressure), None) => StandardState::Gas { pressure },
        (None, Some(molarity)) => StandardState::Solution { molarity },
        _ => {
            return Err(invalid(
                &format!("answer.species.{}", species.label),
                "a record states what its free energy is referred to: exactly one of \
                 `pressure` (Pascals, an ideal-gas standard state) and `molarity` (mol/L)"
                    .into(),
            ));
        }
    };
    Ok(State {
        label: species.label.clone(),
        temperature: species.temperature,
        standard_state,
        electronic_energy: species.electronic_energy,
        zero_point_energy: species.zero_point_energy,
        enthalpy_correction: species.enthalpy_correction,
        gibbs_correction: species.gibbs_correction,
        entropy: species.entropy,
        rotational_symmetry_number: species.symmetry_number.unwrap_or(1),
        sources: sources(&species.label, "", &species.terms, sharing)?,
        omitted: species.omitted.clone(),
    })
}

/// A supplied number with its own error sources.
fn quantity(label: &str, value: &AnswerValueSpec) -> Result<Quantity> {
    Ok(Quantity {
        label: label.to_owned(),
        value: value.value,
        sources: sources(label, "", &value.terms, &[])?,
        omitted: value.omitted.clone(),
    })
}

/// A solvation free energy and what it is a transfer between.
fn solvation(owner: &str, given: &AnswerSolvationSpec, sharing: &[TermKind]) -> Result<Solvation> {
    let field = format!("answer.species.{owner}.solvation");
    let convention = match (
        given.convention.to_ascii_lowercase().as_str(),
        given.pressure,
        given.molarity,
    ) {
        ("fixed_concentration", None, None) => SolvationConvention::FixedConcentration,
        ("gas_to_solution", Some(pressure), Some(molarity)) => {
            SolvationConvention::GasToSolution { pressure, molarity }
        }
        (other, _, _) => {
            return Err(invalid(
                &field,
                format!(
                    "expected convention \"fixed_concentration\" (gas and solution at one \
                     concentration; no pressure or molarity) or \"gas_to_solution\" with both \
                     `pressure` (Pa) and `molarity` (mol/L); got {other:?}"
                ),
            ));
        }
    };
    Ok(Solvation {
        free_energy: Quantity {
            label: format!("ΔG_solv({owner})"),
            value: given.free_energy,
            sources: sources(owner, "solvation:", &given.terms, sharing)?,
            omitted: given.omitted.clone(),
        },
        convention,
    })
}

/// A species of a pka or redox job: its gas-phase record and its solvation.
fn solvated(species: &AnswerSpeciesSpec, sharing: &[TermKind]) -> Result<Solvated> {
    let given = species.solvation.as_ref().ok_or_else(|| QError::Internal {
        location: "answers::solvated".into(),
        message: format!(
            "{:?} reached the cycle with no solvation free energy; `admit_species` requires one",
            species.label
        ),
    })?;
    Ok(Solvated {
        gas: state(species, sharing)?,
        solvation: solvation(&species.label, given, sharing)?,
    })
}

/// The one species of `role`, which [`admit_species`] counted.
fn one<'a>(block: &'a AnswerSpec, role: &str) -> Result<&'a AnswerSpeciesSpec> {
    block
        .species
        .iter()
        .find(|species| species.role.as_deref() == Some(role))
        .ok_or_else(|| QError::Internal {
            location: "answers::evaluate".into(),
            message: format!("no species of role {role:?} reached the relation"),
        })
}

fn value(propagated: &Propagated, label: &str, units: &str) -> AnswerValue {
    AnswerValue {
        label: label.to_owned(),
        value: propagated.value,
        minus: propagated.minus,
        plus: propagated.plus,
        units: units.to_owned(),
    }
}

/// What a relation's result becomes on a job result, once its own parts are
/// attached.
struct Evaluated {
    info: AnswerInfo,
    budget: Budget,
    warnings: Vec<Warning>,
}

/// The verdict on `task.target`, and the warning that names the term to
/// improve when the supplied budget does not meet it.
#[allow(
    clippy::too_many_arguments,
    reason = "the verdict reads the answer, its governing energy and the target, each once"
)]
fn assess(
    ctx: &Ctx,
    resolved: &Controls,
    relation: &target::Relation,
    answered: &Propagated,
    energy: &Propagated,
    energy_label: &str,
    requested_target: Option<&str>,
    warnings: &mut Vec<Warning>,
) -> Result<Option<AnswerTarget>> {
    let assessed = match (resolved.target.as_ref(), requested_target) {
        (Some(parsed), Some(text)) => {
            let assessment = target::assess(ctx, parsed, relation, answered, energy)?;
            if !assessment.met {
                let first = assessment.requirements.first();
                warnings.push(Warning {
                    code: TARGET_WARNING.into(),
                    severity: Severity::Warning,
                    stage: STAGE.into(),
                    message: format!(
                        "the target {text:?} is a tolerance of {:.3e} Eh on {energy_label}, and \
                         the budget of the supplied thermochemistry {}{}. Nothing was \
                         recomputed: an answer job evaluates the thermochemistry it is given",
                        assessment.tolerance,
                        assessment.achieved.map_or_else(
                            || "is incomplete and has no interval".to_owned(),
                            |achieved| format!("has a half-width of {achieved:.3e} Eh"),
                        ),
                        first.map_or_else(String::new, |next| match next.required {
                            Some(required) => format!(
                                "; the term to improve first is {:?}, which must come down \
                                 from {:.3e} to {required:.3e} Eh with the others unchanged",
                                next.id, next.current
                            ),
                            None => format!(
                                "; the largest term is {:?} at {:.3e} Eh, and removing it \
                                 entirely would still leave {:.3e} Eh",
                                next.id, next.current, next.floor
                            ),
                        }),
                    ),
                });
            }
            // A linear answer against a reference (a relative pKa, a
            // potential) carries the reference's own terms on the answer and
            // not on the free energy: the ladder is climbed over the answer's
            // energy equivalent, which holds both.
            let climbed = match relation {
                target::Relation::Pka { .. } | target::Relation::Potential { .. } => {
                    target::energy_equivalent(ctx, relation, answered).ok()
                }
                _ => None,
            };
            let contract = ladder::climb(climbed.as_ref().unwrap_or(energy), assessment.tolerance);
            Some(AnswerTarget {
                temperature_match: target::temperature_match(parsed, relation),
                contract: Some(contract),
                requested: text.to_owned(),
                tolerance: assessment.tolerance,
                achieved: assessment.achieved,
                met: assessment.met,
                basis: assessment.basis,
                uniform_scale: assessment.uniform_scale,
                dominant: assessment.dominant.clone(),
                requirements: assessment
                    .requirements
                    .iter()
                    .map(|requirement| AnswerRequirement {
                        id: requirement.id.clone(),
                        kind: requirement.kind,
                        current: requirement.current,
                        required: requirement.required,
                        floor: requirement.floor,
                    })
                    .collect(),
            })
        }
        _ => None,
    };
    Ok(assessed)
}

/// The part of the block every relation fills the same way: the answer, the
/// governing free energy, and the dominant-term report of the answer's own
/// interval.
#[allow(
    clippy::too_many_arguments,
    reason = "one result's answer, its governing energy and their labels, each read once"
)]
fn assemble(
    ctx: &Ctx,
    resolved: &Controls,
    block: &AnswerSpec,
    states: &[(String, &State)],
    answer: (&Propagated, &str, &str),
    governing: (&Propagated, &str),
    route: String,
    standard_state: String,
    relation: &target::Relation,
    requested_target: Option<&str>,
) -> Result<Evaluated> {
    let (answered, label, units) = answer;
    let (energy, energy_label) = governing;
    let mut warnings = Vec::new();
    let assessed = assess(
        ctx,
        resolved,
        relation,
        answered,
        energy,
        energy_label,
        requested_target,
        &mut warnings,
    )?;
    let propagation = match answered.route {
        Route::Linear => "linear",
        Route::MonotoneEndpoints => "monotone_endpoints",
        Route::FirstOrder => "first_order",
    };
    let species = block
        .species
        .iter()
        .map(|given| {
            let found = states
                .iter()
                .find(|(label, _)| *label == given.label)
                .map(|(_, state)| *state);
            AnswerSpecies {
                label: given.label.clone(),
                role: given
                    .role
                    .clone()
                    .unwrap_or_else(|| format!("coefficient {:+}", given.coefficient.unwrap_or(0))),
                run_id: given.run_id.clone(),
                gibbs: found.map_or(f64::NAN, State::gibbs),
                standard_state: found
                    .map_or_else(String::new, |state| state.standard_state.describe()),
                computed: None,
            }
        })
        .collect();
    let info = AnswerInfo {
        kind: resolved.kind.label().to_owned(),
        answer: value(answered, label, units),
        basis: answered.basis,
        combination: answered.combination,
        propagation: propagation.to_owned(),
        route,
        temperature: states
            .first()
            .map_or(f64::NAN, |(_, state)| state.temperature),
        standard_state,
        free_energy: value(energy, energy_label, "Eh"),
        contributions: answered
            .contributions
            .iter()
            .map(|contribution| AnswerContribution {
                id: contribution.source.id.clone(),
                kind: contribution.source.kind,
                basis: contribution.source.basis,
                at_upper: contribution.source.at_upper,
                at_lower: contribution.source.at_lower,
                fraction: contribution.fraction,
            })
            .collect(),
        dominant: answered
            .dominant()
            .map(|contribution| contribution.source.id.clone()),
        omitted: answered.omitted.clone(),
        species,
        rate: None,
        equilibrium: None,
        acidity: None,
        redox: None,
        target: assessed,
        climb: None,
    };
    // The job's own error budget is that of the governing free energy, in
    // Hartree: each source's reach on it, by the rule that combined them.
    let budget = Budget {
        omitted: energy.omitted.clone(),
        terms: energy
            .contributions
            .iter()
            .map(|contribution| contribution.source.as_error_term())
            .collect(),
        combination: energy.combination,
    };
    Ok(Evaluated {
        info,
        budget,
        warnings,
    })
}

/// The parts of a rate constant a result states beside it.
fn rate_parts(found: &tst::Rate) -> AnswerRate {
    let tunnelling_name = match found.tunnelling.model {
        tunnelling::Model::None => "none",
        tunnelling::Model::Wigner { .. } => "wigner",
        tunnelling::Model::Eckart { .. } => "eckart",
    };
    AnswerRate {
        molecularity: found.molecularity,
        enthalpy_of_activation: found.enthalpy_of_activation,
        entropy_of_activation: found.entropy_of_activation,
        forward_barrier: found.forward_barrier,
        reverse_barrier: found.reverse_barrier,
        frequency_factor: found.frequency_factor,
        standard_concentration: found.standard_concentration,
        path_degeneracy: found.path_degeneracy,
        symmetry: match found.symmetry {
            tst::Symmetry::InPartitionFunctions => {
                "rotational symmetry numbers counted inside the records' entropies".into()
            }
            tst::Symmetry::PathDegeneracy(_) => "an explicit reaction-path degeneracy, with \
                every record's rotational symmetry number divided out first"
                .into(),
        },
        tunnelling: tunnelling_name.to_owned(),
        transmission: found.tunnelling.kappa,
        reduced_frequency: found.tunnelling.reduced_frequency,
        transmission_quadrature_error: found.tunnelling.quadrature_error,
        activation_energy: found.arrhenius.activation_energy,
        prefactor: found.arrhenius.prefactor,
        tunnelling_activation_term: found.arrhenius.tunnelling_term,
        tunnelling_derivative: match found.arrhenius.tunnelling_derivative {
            tst::Derivative::NotApplied => "no correction, so zero".into(),
            tst::Derivative::Analytic => "differentiated in closed form".into(),
            tst::Derivative::CentralDifference { relative_step } => format!(
                "by a central difference at a relative temperature step of {relative_step:e}"
            ),
        },
        cm3_per_molecule_second: found
            .cm3_per_molecule_second()
            .ok()
            .map(|(lower, value, upper)| [lower, value, upper]),
        transmission_uncertainty: None,
        kappa_interval: None,
        forward_barrier_interval: None,
        reverse_barrier_interval: None,
    }
}

/// The rate constant and its governing energy, with the transmission
/// coefficient's dependence on the imaginary wavenumber and, for Eckart, on
/// the barrier heights carried when there is anything to carry; and the
/// statement of what was done either way.
struct Transmitted {
    constant: Propagated,
    governing: Propagated,
    label: &'static str,
    statement: Option<String>,
    kappa: Option<[f64; 3]>,
    barriers: Option<([f64; 3], Option<[f64; 3]>)>,
}

/// `[lower, value, upper]` of a propagated quantity.
fn interval(quantity: &Propagated) -> [f64; 3] {
    [quantity.lower(), quantity.value, quantity.upper()]
}

/// The rate of `input` with `κ`'s uncertainty carried. With nothing to carry
/// — no correction, or no source on the wavenumber or on a record that fixes
/// the Eckart barrier — the rate is `tst::run`'s with `κ` held fixed, to the
/// bit.
fn transmitted(
    ctx: &Ctx,
    input: &tst::Input<'_>,
    saddle: &AnswerSpeciesSpec,
) -> Result<(tst::Rate, Transmitted)> {
    let terms = &saddle.imaginary_wavenumber_terms;
    let wavenumber_sources =
        if terms.is_empty() || matches!(input.tunnelling, tst::Tunnelling::None) {
            Vec::new()
        } else {
            transmission::sources(&saddle.label, input.imaginary_wavenumber, terms)?
        };
    let carried = transmission_rate::run(
        ctx,
        &transmission_rate::Input {
            rate: *input,
            wavenumber_sources: &wavenumber_sources,
        },
    )?;
    let found = carried.rate.clone();
    let fixed = |statement: Option<String>| Transmitted {
        constant: found.constant.clone(),
        governing: found.free_energy_of_activation.clone(),
        label: "ΔG‡",
        statement,
        kappa: None,
        barriers: None,
    };
    let nothing_carried = match carried.carried {
        transmission_rate::Carried::NoCorrection => return Ok((found.clone(), fixed(None))),
        transmission_rate::Carried::Wigner { wavenumber_sources } => wavenumber_sources == 0,
        transmission_rate::Carried::Eckart {
            wavenumber_sources,
            barrier_sources,
        } => wavenumber_sources == 0 && barrier_sources == 0,
    };
    if nothing_carried {
        let statement = fixed(Some(
            "not propagated: κ is held fixed, because neither the saddle's imaginary wavenumber \
             nor (for Eckart) any record that fixes the barrier carries an error term (a \
             frequencies job reports none on a wavenumber); the interval leaves out κ's own \
             uncertainty"
                .into(),
        ));
        return Ok((found.clone(), statement));
    }
    let barriers =
        matches!(carried.carried, transmission_rate::Carried::Eckart { .. }).then(|| {
            (
                interval(&carried.forward_barrier),
                carried.reverse_barrier.as_ref().map(interval),
            )
        });
    Ok((
        found,
        Transmitted {
            kappa: Some(interval(&carried.kappa)),
            barriers,
            statement: Some(carried.carried.statement()),
            constant: carried.constant,
            governing: carried.effective_barrier,
            label: "ΔG‡ − k_BT ln κ",
        },
    ))
}

fn rate(ctx: &Ctx, spec: &JobSpec, block: &AnswerSpec, resolved: &Controls) -> Result<Evaluated> {
    let by_role = |role: &str| -> Result<Vec<State>> {
        block
            .species
            .iter()
            .filter(|species| species.role.as_deref() == Some(role))
            .map(|species| state(species, &resolved.sharing))
            .collect()
    };
    let reactants = by_role("reactant")?;
    let products = by_role("product")?;
    let saddle_record = one(block, "saddle")?;
    let saddle = state(saddle_record, &resolved.sharing)?;
    let symmetry = block.path_degeneracy.map_or(
        tst::Symmetry::InPartitionFunctions,
        tst::Symmetry::PathDegeneracy,
    );
    let (found, carried) = transmitted(
        ctx,
        &tst::Input {
            reactants: &reactants,
            saddle: &saddle,
            products: (!products.is_empty()).then_some(products.as_slice()),
            molecularity: reactants.len(),
            imaginary_wavenumber: saddle_record.imaginary_wavenumber.unwrap_or(f64::NAN),
            symmetry,
            tunnelling: resolved.tunnelling,
            combination: resolved.combination,
        },
        saddle_record,
    )?;
    let units = match found.units {
        tst::Units::PerSecond => "s^-1",
        tst::Units::PerMolarPerSecond => "L mol^-1 s^-1",
        tst::Units::PerMolarSquaredPerSecond => "L^2 mol^-2 s^-1",
    };
    let states: Vec<(String, &State)> = reactants
        .iter()
        .chain(std::iter::once(&saddle))
        .chain(&products)
        .map(|state| (state.label.clone(), state))
        .collect();
    let mut evaluated = assemble(
        ctx,
        resolved,
        block,
        &states,
        (&carried.constant, "k", units),
        (&carried.governing, carried.label),
        format!(
            "canonical transition-state theory (Eyring), k = κ σ (k_BT/h) (c°)^(1−m) \
             exp(−ΔG‡/k_BT), with {}",
            match found.tunnelling.model {
                tunnelling::Model::None => "no tunnelling correction (κ = 1)",
                tunnelling::Model::Wigner { .. } => "the Wigner tunnelling correction",
                tunnelling::Model::Eckart { .. } =>
                    "the thermally averaged Eckart tunnelling correction",
            }
        ),
        found.standard_state.describe(),
        &target::Relation::Rate {
            temperature: found.temperature,
        },
        spec.task.target.as_deref(),
    )?;
    for warning in &found.warnings {
        evaluated.warnings.push(Warning {
            code: warning.code.into(),
            severity: Severity::Warning,
            stage: STAGE.into(),
            message: warning.message.clone(),
        });
    }
    let mut parts = rate_parts(&found);
    parts.transmission_uncertainty = carried.statement;
    parts.kappa_interval = carried.kappa;
    if let Some((forward, reverse)) = carried.barriers {
        parts.forward_barrier_interval = Some(forward);
        parts.reverse_barrier_interval = reverse;
    }
    if carried.label != "ΔG‡" {
        parts.cm3_per_molecule_second = (found.units == tst::Units::PerMolarPerSecond).then(|| {
            let factor = 1000.0 / qemicore_opt::answers::AVOGADRO;
            [
                carried.constant.lower() * factor,
                carried.constant.value * factor,
                carried.constant.upper() * factor,
            ]
        });
    }
    evaluated.info.rate = Some(parts);
    Ok(evaluated)
}

fn equilibrium_constant(
    ctx: &Ctx,
    spec: &JobSpec,
    block: &AnswerSpec,
    resolved: &Controls,
) -> Result<Evaluated> {
    let records = block
        .species
        .iter()
        .map(|species| state(species, &resolved.sharing))
        .collect::<Result<Vec<State>>>()?;
    let participants: Vec<equilibrium::Participant<'_>> = block
        .species
        .iter()
        .zip(&records)
        .map(|(species, state)| equilibrium::Participant {
            coefficient: species.coefficient.unwrap_or(0),
            state,
        })
        .collect();
    let found = equilibrium::run(
        ctx,
        &equilibrium::Input {
            participants: &participants,
            combination: resolved.combination,
        },
    )?;
    let states: Vec<(String, &State)> = records
        .iter()
        .map(|state| (state.label.clone(), state))
        .collect();
    let standard_state = format!(
        "each species at the standard state of its own record ({})",
        found
            .standard_states
            .iter()
            .map(|(label, _, standard)| format!("{label}: {}", standard.describe()))
            .collect::<Vec<_>>()
            .join("; ")
    );
    let mut evaluated = assemble(
        ctx,
        resolved,
        block,
        &states,
        (&found.constant, "K", "dimensionless"),
        (&found.free_energy, "ΔG°"),
        "the thermodynamic equilibrium constant, K = exp(−ΔG°/k_BT)".into(),
        standard_state,
        &target::Relation::Equilibrium {
            temperature: found.temperature,
        },
        spec.task.target.as_deref(),
    )?;
    evaluated.info.equilibrium = Some(AnswerEquilibrium {
        enthalpy: found.enthalpy,
        entropy: found.entropy,
        concentration_constant: value(
            &found.concentration_constant,
            "K_c",
            &format!("(mol/L)^{}", found.delta_nu),
        ),
        delta_nu: found.delta_nu,
        pressure_constant: found
            .pressure_constant
            .as_ref()
            .map(|constant| value(constant, "K_p", &format!("bar^{}", found.delta_nu))),
        van_t_hoff_slope: found.van_t_hoff_slope,
    });
    Ok(evaluated)
}

fn pka(ctx: &Ctx, spec: &JobSpec, block: &AnswerSpec, resolved: &Controls) -> Result<Evaluated> {
    let species =
        |role: &str| -> Result<Solvated> { solvated(one(block, role)?, &resolved.sharing) };
    let acid = species("acid")?;
    let base = species("base")?;
    let mut others: Vec<Solvated> = Vec::new();
    let reference_pka = block
        .reference_pka
        .as_ref()
        .map(|given| quantity("reference_pka", given))
        .transpose()?;
    let scheme = match (block.proton.as_ref(), reference_pka.as_ref()) {
        (Some(proton), None) => {
            others.push(Solvated {
                gas: acidity::proton_gas(acid.gas.temperature, proton.pressure)?,
                solvation: solvation("H+", &proton.solvation, &[])?,
            });
            acidity::Scheme::Direct {
                acid: &acid,
                base: &base,
                proton: &others[0],
            }
        }
        (None, Some(reference)) => {
            others.push(species("reference_acid")?);
            others.push(species("reference_base")?);
            acidity::Scheme::Relative {
                acid: &acid,
                base: &base,
                reference_acid: &others[0],
                reference_base: &others[1],
                reference_pka: reference,
            }
        }
        _ => {
            return Err(QError::Internal {
                location: "answers::pka".into(),
                message: "a pka job reached its cycle with both or neither of the proton and \
                          the reference; `admit_species` requires exactly one"
                    .into(),
            });
        }
    };
    let found = acidity::run(
        ctx,
        &acidity::Input {
            scheme,
            combination: resolved.combination,
        },
    )?;
    let states: Vec<(String, &State)> = [&acid, &base]
        .into_iter()
        .chain(others.iter().filter(|_| block.proton.is_none()))
        .map(|solvated| (solvated.gas.label.clone(), &solvated.gas))
        .collect();
    let mut evaluated = assemble(
        ctx,
        resolved,
        block,
        &states,
        (&found.pka, "pKa", "pKa units"),
        (&found.free_energy, "ΔG°(aq)"),
        match found.route {
            acidity::Route::Direct => "the direct thermodynamic cycle through the gas phase, \
                HA(aq) → A⁻(aq) + H⁺(aq), with the proton an ideal gas at the stated pressure \
                and its solvation free energy as supplied"
                .into(),
            acidity::Route::Relative => "the relative (isodesmic) cycle against a reference \
                acid of supplied pKa, HA + Ref⁻ → A⁻ + HRef, in which the proton cancels"
                .into(),
        },
        format!(
            "every species brought to {} before the cycle is summed (the species' own records \
             are listed at theirs)",
            found.standard_state.describe()
        ),
        &target::Relation::Pka {
            temperature: found.temperature,
        },
        spec.task.target.as_deref(),
    )?;
    evaluated.info.acidity = Some(AnswerAcidity {
        standard_state_correction: found.standard_state_correction,
        proton_free_energy: found.proton_free_energy,
    });
    Ok(evaluated)
}

fn potential(
    ctx: &Ctx,
    spec: &JobSpec,
    block: &AnswerSpec,
    resolved: &Controls,
) -> Result<Evaluated> {
    let missing = |member: &str| QError::Internal {
        location: "answers::potential".into(),
        message: format!("a redox job reached its relation with no `{member}`"),
    };
    let oxidized = solvated(one(block, "oxidized")?, &resolved.sharing)?;
    let reduced = solvated(one(block, "reduced")?, &resolved.sharing)?;
    let electrode = block
        .reference_electrode
        .as_ref()
        .ok_or_else(|| missing("reference_electrode"))?;
    let reference = redox::Reference {
        label: electrode.label.clone(),
        absolute_potential: quantity("reference_electrode", &electrode.absolute_potential)?,
        convention: spelled(
            "answer.reference_electrode.convention",
            &electrode.convention,
            &ELECTRON,
        )?,
    };
    let convention = resolved
        .electron
        .ok_or_else(|| missing("electron_convention"))?;
    let electrons = block.electrons.ok_or_else(|| missing("electrons"))?;
    let found = redox::run(
        ctx,
        &redox::Input {
            oxidized: &oxidized,
            reduced: &reduced,
            electrons,
            convention,
            reference: &reference,
            combination: resolved.combination,
        },
    )?;
    let states = vec![
        (oxidized.gas.label.clone(), &oxidized.gas),
        (reduced.gas.label.clone(), &reduced.gas),
    ];
    let mut evaluated = assemble(
        ctx,
        resolved,
        block,
        &states,
        (&found.relative, "E", "V"),
        (&found.free_energy, "ΔG°(aq)"),
        format!(
            "the reduction potential from the cycle through the gas phase, Ox + {electrons} e⁻ \
             → Red, E = −ΔG°/(nF) less the absolute potential of {}",
            found.reference
        ),
        format!(
            "both species brought to {} (their own records are listed at theirs)",
            found.standard_state.describe()
        ),
        &target::Relation::Potential { electrons },
        spec.task.target.as_deref(),
    )?;
    evaluated.info.redox = Some(AnswerRedox {
        electrons: found.electrons,
        absolute: value(&found.absolute, "E(absolute)", "V"),
        reference: found.reference.clone(),
        electron_convention: name_of(&ELECTRON, found.electron.convention).to_owned(),
        electron_free_energy: found.electron.free_energy,
    });
    Ok(evaluated)
}

fn evaluate(ctx: &Ctx, canonical: &JobSpec, resolved: &Controls) -> Result<Evaluated> {
    let block = canonical.answer.as_ref().ok_or_else(|| QError::Internal {
        location: "answers::evaluate".into(),
        message: "an answer job reached its relation with no block".into(),
    })?;
    match resolved.kind {
        Kind::Rate => rate(ctx, canonical, block, resolved),
        Kind::Equilibrium => equilibrium_constant(ctx, canonical, block, resolved),
        Kind::Pka => pka(ctx, canonical, block, resolved),
        Kind::Redox => potential(ctx, canonical, block, resolved),
    }
}

/// Whether the job gives any species as a structure.
fn has_computed(spec: &JobSpec) -> bool {
    spec.answer
        .as_ref()
        .is_some_and(|block| !block.computed.is_empty())
}

/// Evaluate a canonical job: directly, or — with computed species — after
/// running their jobs and writing their records into the block, with each
/// species' provenance on the result, and climbing the contract when the
/// block asks for it ([`climb`]).
fn evaluate_job(ctx: &Ctx, canonical: &JobSpec, resolved: &Controls) -> Result<Evaluated> {
    if !has_computed(canonical) {
        return evaluate(ctx, canonical, resolved);
    }
    let (materialised, computed) = computed::materialise(ctx, canonical)?;
    let again = controls(&materialised, resolved.kind)?;
    let mut evaluated = evaluate(ctx, &materialised, &again)?;
    if canonical.answer.as_ref().is_some_and(|block| block.climb) {
        evaluated = climb::climb(ctx, resolved.kind, &materialised, &computed, evaluated)?;
    }
    for species in &mut evaluated.info.species {
        if let Some((_, found)) = computed.iter().find(|(label, _)| *label == species.label) {
            species.computed = Some(found.provenance.clone());
        }
    }
    Ok(evaluated)
}

fn info(resolved: &Controls, computed: bool) -> PlanInfo {
    let level = match resolved.kind {
        Kind::Rate => format!("TST/{}", name_of(&TUNNELLING, resolved.tunnelling)),
        Kind::Equilibrium => "equilibrium".to_owned(),
        Kind::Pka => "pKa/thermodynamic-cycle".to_owned(),
        Kind::Redox => "redox/thermodynamic-cycle".to_owned(),
    };
    let rationale = if computed {
        "pinned: a relation evaluated over the thermochemistry of the species the job \
         supplied and of those in answer.computed, each of which ran an optimisation, a \
         frequencies job and, on a pka or redox job, a continuum single point at the level its \
         entry names (with answer.climb, then a single point at the level the contract chose \
         for its share of the target)"
    } else {
        "pinned: a relation evaluated over the thermochemistry the job supplied; no \
         electronic structure is run, and the levels of theory are those of the species' own \
         jobs"
    };
    PlanInfo {
        level,
        rationale: rationale.into(),
        contract: None,
    }
}

/// Bytes an answer job is admitted for: the species records and the result
/// that restates them, generously.
fn required_bytes(spec: &JobSpec) -> u64 {
    let species = spec.answer.as_ref().map_or(0, |block| block.species.len());
    (species as u64 + 1) * 64 * 1024
}

/// Plan an answer job: the canonical document and the statement of what it
/// costs. The relation is evaluated and its value discarded, so that a plan
/// is not returned for a job the relation refuses.
///
/// # Errors
/// As [`validate_request`] and the relations' own refusals, plus
/// cancellation.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    let canonical = canonical(spec)?;
    let kind = requested(&canonical).ok_or_else(|| QError::Internal {
        location: "answers::plan".into(),
        message: "the canonical document names no answer".into(),
    })?;
    let resolved = controls(&canonical, kind)?;
    let computed = has_computed(&canonical);
    let mut required = required_bytes(&canonical);
    if computed {
        // Nothing has run, so the relation cannot be evaluated: each computed
        // species' jobs are planned instead, at its starting structure, so
        // that whatever they would refuse at the door is refused here.
        if let Some(block) = canonical.answer.as_ref() {
            for entry in &block.computed {
                for job in computed::stand_ins(entry, block.solvation_model.as_ref())? {
                    ctx.check_cancelled()?;
                    let planned = crate::plan::plan(&job, ctx.memory().limit())?;
                    required = required.max(planned.memory.required_bytes);
                }
            }
        }
    } else {
        // The relation is closed-form: evaluating it is the cheapest way to
        // give the plan every refusal the run would give — records at
        // different temperatures, an inconsistent record, a target in the
        // wrong units.
        evaluate(ctx, &canonical, &resolved)?;
    }
    let ceiling = ctx.memory().limit();
    Ok(PlanDocument {
        ecp: None,
        x2c: None,
        schema: PLAN_SCHEMA.into(),
        run_id: canonical.content_hash()?.short(),
        formula: String::new(),
        plan: info(&resolved, computed),
        basis: BasisNeed {
            name: "none".into(),
            functions: 0,
            auxiliary_functions: None,
        },
        memory: MemoryNeed {
            fock: "not_applicable/answer".into(),
            dense_bytes: 0,
            fitted_bytes: None,
            required_bytes: required,
            ceiling_bytes: ceiling,
            fits: required <= ceiling,
            dense_fits: true,
        },
        cost: CostEstimate::NotYet {
            not_yet: if computed {
                "no timing model covers an answer job with computed species: each runs a \
                 geometry optimisation, a frequencies job and a continuum single point, and \
                 neither the optimisation's iteration count nor the continuum's cost has a \
                 measured model. Plan the three jobs of a species on their own for what is \
                 known of each; the memory above is the largest of them at the starting \
                 structure"
                    .into()
            } else {
                "no timing model, and none is needed to decide whether to run: an answer \
                      job evaluates a closed-form relation over the species it is given — and, \
                      for the Eckart correction, a one-dimensional quadrature of the \
                      transmission probability — with no electronic structure, no integrals \
                      and no iteration. The cost that matters is that of the species' own \
                      frequency jobs, which this job does not run and does not price"
                    .into()
            },
        },
        calibration: Vec::new(),
        spec: canonical,
    })
}

/// Run an answer job.
///
/// A request the door refuses and cancellation are errors, as they are for
/// [`plan`]. What the relation refuses once it is evaluated — records at
/// different temperatures, an inconsistent record, a target in the wrong
/// units — is a failed result that carries the run id and the error.
///
/// # Errors
/// As [`validate_request`], plus cancellation and memory admission.
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    let canonical = canonical(spec)?;
    let kind = requested(&canonical).ok_or_else(|| QError::Internal {
        location: "answers::execute".into(),
        message: "the canonical document names no answer".into(),
    })?;
    let resolved = controls(&canonical, kind)?;
    ctx.memory().check(required_bytes(&canonical))?;
    let id = canonical.content_hash()?.short();
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.0),
        String::new(),
        QError::Internal {
            location: "answers::execute".into(),
            message: "the relation was not evaluated".into(),
        },
    );
    result.run.engine = ENGINE.into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    result.plan = info(&resolved, has_computed(&canonical));
    match evaluate_job(ctx, &canonical, &resolved) {
        Ok(evaluated) => {
            result.answer = Some(evaluated.info);
            result.unc = evaluated.budget;
            result.warnings = evaluated.warnings;
            result.status = if result.warnings.is_empty() {
                Status::Ok
            } else {
                Status::Warn
            };
            result.error = None;
        }
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => result.error = Some(error),
    }
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    result.remediation = crate::remediation::suggest(&result, spec);
    Ok(result)
}

/// Whether a stored result is one this build's answer path produced: the
/// block is present and names the relation the job asks for.
pub(crate) fn cache_is_current(result: &CalcResult, spec: &JobSpec) -> bool {
    match (requested(spec), result.answer.as_ref()) {
        (Some(kind), Some(block)) => block.kind == kind.label(),
        _ => false,
    }
}

/// A species record filled from a stored frequency result: its electronic
/// energy, the thermochemical corrections and conditions of its `thermo`
/// block, the error terms of its budget and, for a saddle, its imaginary
/// wavenumber.
///
/// The record names `run_id` as its provenance. Its error terms carry no
/// explicit identity, so whether they are shared with another species is
/// decided by the job's `answer.error_sharing`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the run for a result that failed,
/// carries no thermochemistry, or — for a `saddle` — does not have exactly
/// one imaginary mode, and for a minimum that has one.
pub fn species_from_result(
    result: &CalcResult,
    label: &str,
    role: Option<&str>,
    coefficient: Option<i32>,
) -> Result<AnswerSpeciesSpec> {
    let run = result.run.id.as_str();
    let unusable = |why: String| invalid("--run", format!("the stored run {run:?} {why}"));
    if result.status == Status::Fail || result.error.is_some() {
        return Err(unusable("is a failed calculation".into()));
    }
    let thermo = result.thermo.as_ref().ok_or_else(|| {
        unusable(
            "carries no thermochemistry: an answer is evaluated from the free energy of a \
             task.prop = \"frequencies\" job"
                .into(),
        )
    })?;
    if !result.energy.total.is_finite() {
        return Err(unusable("has no finite total energy".into()));
    }
    let (imaginary, lowest) = match (&result.freq, &result.freq_analytic) {
        (Some(block), _) => (block.imaginary, block.wavenumbers.first().copied()),
        (None, Some(block)) => (block.imaginary, block.wavenumbers.first().copied()),
        (None, None) => return Err(unusable("carries no frequencies".into())),
    };
    let saddle = role == Some("saddle");
    let imaginary_wavenumber = match (saddle, imaginary) {
        (true, 1) => lowest.filter(|wavenumber| *wavenumber < 0.0),
        (false, 0) => None,
        (true, found) => {
            return Err(unusable(format!(
                "has {found} imaginary modes, and a first-order saddle has exactly one"
            )));
        }
        (false, found) => {
            return Err(unusable(format!(
                "has {found} imaginary mode{}: it is not a minimum, and its harmonic free \
                 energy is not that of a stable species. Give it the role \"saddle\" if it is \
                 the transition state",
                if found == 1 { "" } else { "s" }
            )));
        }
    };
    if saddle && imaginary_wavenumber.is_none() {
        return Err(unusable(
            "reports one imaginary mode and no negative wavenumber to read it from".into(),
        ));
    }
    Ok(AnswerSpeciesSpec {
        label: label.to_owned(),
        role: role.map(str::to_owned),
        coefficient,
        run_id: Some(run.to_owned()),
        temperature: thermo.temperature,
        pressure: Some(thermo.pressure),
        molarity: None,
        electronic_energy: result.energy.total,
        zero_point_energy: thermo.zero_point_energy,
        enthalpy_correction: thermo.enthalpy,
        gibbs_correction: thermo.gibbs,
        entropy: thermo.entropy,
        symmetry_number: thermo.symmetry_number,
        imaginary_wavenumber,
        imaginary_wavenumber_terms: Vec::new(),
        terms: result
            .unc
            .terms
            .iter()
            .map(|term| AnswerTermSpec {
                id: None,
                term: term.clone(),
                effect: None,
            })
            .collect(),
        omitted: result.unc.omitted.clone(),
        solvation: None,
    })
}

/// The way through a refusal or a warning of an answer job.
pub(crate) fn remediation(
    trigger: &str,
    message: &str,
    spec: &JobSpec,
) -> Vec<qemicore_common::schema::remediation::Remediation> {
    use qemicore_common::schema::remediation::{PatchOp, Remediation};
    match trigger {
        "TUNNEL_WIGNER_RANGE" => vec![
            Remediation::patch(
                trigger,
                vec![PatchOp::replace("/answer/tunnelling", "eckart")],
                "the thermally averaged Eckart transmission, which is not a truncated series \
                 and stays valid where the Wigner correction does not; it needs the products \
                 (species of role \"product\") for the reverse barrier",
            )
            .closing_with("success, or INVALID_INPUT naming the missing products"),
        ],
        TARGET_WARNING => vec![Remediation::alternative(
            trigger,
            "recompute the species at a level whose error term is smaller",
            "the result's answer.target.requirements lists, per error source, how far it must \
             come down for the target to be met; the first entry is the one to improve. An \
             answer job recomputes nothing: rerun that species' frequency job at a better \
             level and fill the block again",
        )],
        "UNSUPPORTED" if message.contains("on an answer job") => {
            vec![Remediation::alternative(
                trigger,
                "drop everything but answer, task.prop, task.target, task.intent and \
                 task.experiment",
                READS,
            )]
        }
        "INVALID_INPUT"
            if requested(spec).is_some()
                && spec.answer.is_none()
                && message.contains("carries none") =>
        {
            vec![Remediation::alternative(
                trigger,
                "qemicore answer-species --db <store> --run <id> --label <name> [--role <role>]",
                "prints one species record filled from a stored frequency result, to be \
                 placed in answer.species",
            )]
        }
        _ => Vec::new(),
    }
}

/// What the capabilities document says a caller can request of the answer
/// jobs, assembled from the constants this module and the relations enforce.
#[allow(
    clippy::too_many_lines,
    reason = "one document, every relation and route of it in one place"
)]
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop = rate, equilibrium, pka or redox, with an `answer` block of species records",
        "properties": PROPERTIES,
        "what_runs": "a relation over supplied thermochemistry; no electronic structure, no store lookup",
        "reads": ["answer", "task.prop", "task.target", "task.intent", "task.experiment"],
        "everything_else": "refused by name: mol.geom must be empty, method and engine unset",
        "identity": "a hash of the numbers in the block: two answers with one run id were computed from the same thermochemistry",
        "species": {
            "max": MAX_SPECIES,
            "record": "label, temperature (K), exactly one of pressure (Pa) and molarity (mol/L), electronic_energy, zero_point_energy, enthalpy_correction, gibbs_correction (Hartree), entropy (Hartree/K), optional symmetry_number, error terms on the free energy (Hartree), omitted contributions, optional run_id as provenance",
            "filled_by": "qemicore answer-species --db <store> --run <id> --label <name> [--role <role>] [--coefficient <n>], from a stored task.prop = frequencies result; a run id the store does not hold is INVALID_INPUT naming it",
            "consistency": "G must equal H - TS to the relations' tolerance; every record of a relation at one temperature"
        },
        "rate": {
            "roles": Kind::Rate.roles(),
            "molecularity": "required, 1, 2 or 3, and equal to the number of reactant records",
            "tunnelling": TUNNELLING.map(|(name, _)| name),
            "tunnelling_default": "none",
            "eckart_needs": "the products, for the reverse barrier",
            "saddle": "carries imaginary_wavenumber, cm^-1, negative",
            "path_degeneracy": "optional; absent, symmetry is counted through the records' symmetry numbers",
            "units": {"unimolecular": "s^-1", "bimolecular": "L mol^-1 s^-1, and cm^3 molecule^-1 s^-1 beside it", "termolecular": "L^2 mol^-2 s^-1"},
            "reports": "k with its interval, the free energy, enthalpy and entropy of activation, the barriers, kappa, Arrhenius E_a and A at the temperature",
            "warnings": ["TUNNEL_WIGNER_RANGE", "TUNNEL_BELOW_CROSSOVER"],
            "transmission_uncertainty": "imaginary_wavenumber_terms on the saddle (cm^-1), and for Eckart every error term on a record that fixes the forward or reverse barrier, are carried into kappa by re-evaluating the correction at each end, as a source on dG‡ - k_BT ln kappa (qemicore_opt::answers::transmission), with answer.rate.kappa_interval and the barrier intervals beside it; with nothing to carry kappa is held fixed and answer.rate.transmission_uncertainty says so; a source along which the effective barrier is not monotone is refused",
            "target_budget": "for a potential or relative pKa the target's budget is the answer's energy equivalent, the reference electrode's literature range included; answer.target.dominant names the dominant source, met or not"
        },
        "equilibrium": {
            "species": "each with a non-zero stoichiometric coefficient and no role",
            "reports": "K, K_c, K_p when every species is a gas, the reaction enthalpy and entropy, the van 't Hoff slope"
        },
        "pka": {
            "roles": Kind::Pka.roles(),
            "cycles": {
                "direct": "answer.proton: the gas-phase proton as an ideal gas at a stated pressure (computed, Sackur-Tetrode) and its solvation free energy with convention and error terms; no default for either",
                "relative": "answer.reference_pka with species of role reference_acid and reference_base"
            },
            "solvation": "every species carries one: free_energy (Hartree), convention fixed_concentration or gas_to_solution with pressure and molarity, error terms",
            "standard_state": "1 mol/L; the conversion is computed and reported",
            "proton_reference": references::PROTON_NAMES,
            "proton_reference_reads": "a named, cited proton solvation free energy with its literature uncertainty as an error term, written out as `proton` in the canonical document; refused beside `proton`"
        },
        "computed": {
            "relations": ["pka", "redox", "equilibrium"],
            "entry": "answer.computed[]: label, role (pka, redox) or a non-zero coefficient (equilibrium), mol, method, optional engine (no engine.thermo), optional temperature (default 298.15 K) and pressure (default 101325 Pa, one atmosphere), resolved into the canonical document",
            "model": "answer.solvation_model: solvent (cpcm or cosmo), dielectric, optional cavity and continuum (method.continuum's controls); required with computed on a pka or redox job, refused on an equilibrium job (gas-phase species) and without computed",
            "certificate": "solvation_model.continuum.certificate: each species' radius parameters become signed error sources (answer term `effect`) shared by id, so a radius common to acid and base cancels as far as their sensitivities agree; combine with answer.combination = quadrature",
            "explicit_shell": {
                "field": "answer.computed[i].explicit_shell (pka and redox): max_waters (default 2, at most 3), candidates (1), seed (0), cycle (midpoint | monomer | cluster), extrapolation (last_increment | geometric), ensemble (lowest | boltzmann), solvent_molarity (55.34); written back resolved",
                "jobs": "for the solute, one water and every placed cluster A.W_n and water cluster W_n: optimize, frequencies and energy in the answer's continuum (a solution-phase geometry protocol); water and its clusters computed once per job and level",
                "placement": "qemicore_opt::cluster_continuum::placement in the potential of the optimised solute's Mulliken charges",
                "cycles": "qemicore_opt::cluster_continuum::cycle::run; the species' solvation free energy is the estimate, with the cycles' model-form and n-convergence terms",
                "reported": "answer.species[].computed.cluster_continuum",
                "refused": "an equilibrium, answer.climb"
            },
            "jobs": ["optimize at the entry's structure", "frequencies at the optimised structure with engine.thermo at the entry's conditions", "pka and redox: energy at the same structure in the continuum"],
            "rate": "refused: a saddle would need a saddle search this route does not run",
            "solvation_free_energy": "the single point's energy_solvated - energy_gas, at fixed concentration; the cycle brings each species from its gas pressure to 1 mol/L (RT ln 24.46 at one atmosphere and 298.15 K)",
            "omitted": [computed::MODEL_OMISSION, computed::NON_ELECTROSTATIC_OMISSION, "the level's method error when the frequencies job's budget has no method term"],
            "identity": "a hash of the structures, levels, conditions and model; each species' run ids are on the result",
            "store": "the jobs are run, not looked up"
        },
        "climb": {
            "request": "answer.climb = true, with task.target and every species in answer.computed; absent or false, nothing is re-run and the run id is unchanged",
            "relations": ["equilibrium"],
            "rule": crate::contract::climb::ONE_LEVEL_RULE,
            "rerun": "every species as a single point at its frequencies job's structure with task.target = the relation's tolerance and task.level = the one level chosen for the relation; the job-level contract reports on that level and tries no other; the record takes the single point's energy, terms and omissions, the thermal corrections staying the frequencies job's",
            "level": "the cheapest rung, by the summed cost prediction, that every species is eligible for and whose claim (the widest over the species' spin classes) is within the tolerance",
            "met_under_the_contract": "every species at that one level, and its claim plus Σ |ν| × each run's own terms within the tolerance",
            "climbs_together": "when the runs' own terms push the relation past its tolerance, every species is re-run at the next level that would hold; answer.climb.abandoned names the levels left",
            "until_2026_11_29": "the tolerance was split T / Σ|ν| between the species and each was given to the job-level contract alone; a graph's network climb still follows that split rule",
            "refused_at_the_door": ["no task.target", "supplied records, alone or beside computed species", "pka and redox: the continuum refuses the contract, in its own words; no fallback"],
            "refused_after_the_first_pass": "when no level claims the tolerance for every species, every species is named with that refusal and the first answer stands; a species whose single point is refused or fails is named, and the answer is the first pass's or, when a level had been run in full, that level's",
            "store": "the single points are run, not looked up, like the computed species' other jobs"
        },
        "redox": {
            "roles": Kind::Redox.roles(),
            "required": ["electrons", "electron_convention", "reference_electrode"],
            "electron_conventions": ELECTRON.map(|(name, _)| name),
            "reference_electrode": "label, absolute_potential (volts, with error terms in volts) and the convention it was derived under, which must be the job's",
            "electrode_reference": references::ELECTRODE_NAMES,
            "electrode_reference_reads": "a named, cited absolute hydrogen-electrode potential with its literature range as an error term, written out as `reference_electrode`; refused beside it",
            "units": "V"
        },
        "intervals": {
            "propagation": "through the relation: linear for a pKa and a potential, by the interval's endpoints for a rate and an equilibrium constant, which makes those intervals asymmetric",
            "combination": COMBINATION.map(|(name, _)| name),
            "combination_default": name_of(&COMBINATION, Combination::default()),
            "error_sharing": "answer.error_sharing lists term kinds that are one source across every species; an explicit id on a term decides for that term; solvation terms are kept apart from gas-phase ones",
            "basis": "the weakest confidence basis among the inputs",
            "incomplete": "a record that names an omitted contribution leaves the answer without an interval",
            "certified_error_bound": false
        },
        "target": {
            "field": "task.target, in the answer's units",
            "forms": ["factor of 2 in k(298.15 K)", "factor of 2 in K", "0.5 pKa", "30 mV", "1 kcal/mol"],
            "reports": "the tolerance on the governing free energy, whether the supplied budget meets it, and per source how far it must come down",
            "recomputes": false,
            "climbs_with": "answer.climb on computed species, see climb",
            "warning": TARGET_WARNING,
            "wrong_units": "INVALID_INPUT",
            "temperature_match_kelvin": target::TEMPERATURE_MATCH_KELVIN,
            "contract": "answer.target.contract: every rung of the contract's ladder, cheapest first, as one heuristic method source on the governing free energy (the energy equivalent of a pKa or potential) replacing the species' method terms, with a verdict met (the cheapest rung that meets it), not_met (and the term that stops the climb) or incomplete; the species are not recomputed"
        },
        "result": {
            "block": "answer",
            "energy": "null: no energy was computed",
            "unc": "the budget of the governing free-energy difference, in Hartree"
        },
        "plan": {"memory": "the species records", "cost": "explicit not_yet: nothing to price"},
        "external_runtime_required": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(body: &str) -> JobSpec {
        JobSpec::from_json(&format!(r#"{{"mol":{{"geom":""}},{body}}}"#)).expect("spec")
    }

    const SPECIES: &str = r#"{"label":"a","coefficient":-1,"temperature":298.15,"pressure":100000.0,"electronic_energy":-1.0,"zero_point_energy":0.01,"enthalpy_correction":0.015,"gibbs_correction":-0.005,"entropy":6.7080328e-5}"#;

    #[test]
    fn the_four_properties_name_an_answer_and_nothing_else_does() {
        for (prop, kind) in [
            ("rate", Kind::Rate),
            ("equilibrium", Kind::Equilibrium),
            ("pka", Kind::Pka),
            ("redox", Kind::Redox),
        ] {
            let job = spec(&format!(r#""task":{{"prop":"{prop}"}}"#));
            assert_eq!(requested(&job), Some(kind));
            assert_eq!(kind.label(), prop);
        }
        assert_eq!(requested(&spec(r#""task":{"prop":"energy"}"#)), None);
        assert_eq!(requested(&spec(r#""task":{"prop":"Rate"}"#)), None);
    }

    #[test]
    fn the_block_is_refused_on_another_property_and_required_on_an_answer() {
        let misplaced = spec(&format!(r#""answer":{{"species":[{SPECIES}]}}"#));
        let error = validate_request(&misplaced).expect_err("misplaced");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(
            error.to_string().contains("task.prop is \"energy\""),
            "{error}"
        );
        let missing = spec(r#""task":{"prop":"rate"}"#);
        let error = validate_request(&missing).expect_err("missing");
        assert_eq!(error.code(), "INVALID_INPUT");
        assert!(error.to_string().contains("answer-species"), "{error}");
        validate_request(&spec(r#""task":{"prop":"energy"}"#)).expect("untouched");
    }

    #[test]
    fn what_an_answer_job_does_not_read_is_refused_by_name() {
        let block = format!(r#""answer":{{"species":[{SPECIES}]}}"#);
        for (extra, names) in [
            (r#""method":{"method":"MP2"}"#, "a level of theory (method)"),
            (r#""engine":{"convergence":1e-9}"#, "engine settings"),
            (r#""params":{"x":1}"#, "params"),
            (
                r#""product":{"geom":"H 0 0 0"}"#,
                "a second structure (product)",
            ),
        ] {
            let job = spec(&format!(
                r#""task":{{"prop":"equilibrium"}},{block},{extra}"#
            ));
            let error = validate_request(&job).expect_err(names);
            assert_eq!(error.code(), "UNSUPPORTED", "{names}: {error}");
            let text = error.to_string();
            assert!(text.contains(names), "{names}: {text}");
            assert!(text.contains("task.prop = \"equilibrium\""), "{text}");
        }
        let job = JobSpec::from_json(&format!(
            r#"{{"mol":{{"geom":"H 0 0 0"}},"task":{{"prop":"equilibrium"}},{block}}}"#
        ))
        .expect("spec");
        let error = validate_request(&job).expect_err("structure");
        assert!(
            error.to_string().contains("a structure (mol.geom)"),
            "{error}"
        );
        let job = spec(&format!(
            r#""task":{{"prop":"equilibrium","molden":true}},{block}"#
        ));
        let error = validate_request(&job).expect_err("task member");
        assert!(
            error.to_string().contains("a task member other than"),
            "{error}"
        );
    }

    #[test]
    fn default_identities_are_private_unless_the_kind_is_shared() {
        let term = |kind: &str| -> AnswerTermSpec {
            serde_json::from_str(&format!(
                r#"{{"term":{{"kind":"{kind}","minus":1e-3,"plus":1e-3,"basis":"heuristic","coverage":null,"source":null}}}}"#
            ))
            .expect("term")
        };
        let terms = vec![term("method"), term("basis"), term("method")];
        let private = sources("a", "", &terms, &[]).expect("sources");
        let ids: Vec<&str> = private.iter().map(|source| source.id.as_str()).collect();
        assert_eq!(ids, ["a/method", "a/basis", "a/method#2"]);
        let shared = sources("a", "", &terms, &[TermKind::Method]).expect("sources");
        let ids: Vec<&str> = shared.iter().map(|source| source.id.as_str()).collect();
        assert_eq!(ids, ["method", "a/basis", "method#2"]);
        let solvation = sources("a", "solvation:", &terms, &[TermKind::Method]).expect("sources");
        assert_eq!(solvation[0].id, "solvation:method");
        assert_eq!(solvation[1].id, "a/solvation:basis");
        let mut named = term("method");
        named.id = Some("my-functional".into());
        let explicit = sources("a", "", &[named], &[TermKind::Method]).expect("sources");
        assert_eq!(explicit[0].id, "my-functional");
    }
}
