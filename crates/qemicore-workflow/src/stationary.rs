//! Quantum at the stationary points: the barrier workflow.
//!
//! The optimizer's quantum story is a workflow, not an algorithm. A quantum
//! computer has nothing to offer the search for a structure; what it may
//! offer is the energy at the structures a classical search found. So the
//! geometry is done classically — optimise the reactant and the product,
//! converge the saddle, follow the reaction path from it — and then the
//! question is asked at the three critical structures: what would a quantum
//! single point at each cost, and what would the barrier's uncertainty be.
//!
//! `expand` writes that as graph steps. Nothing here computes a structure
//! or an energy: every number comes from a step's ordinary job.
//!
//! # The steps
//!
//! | step | job |
//! |---|---|
//! | `reactant.opt`, `product.opt` | `optimize` from the given structures |
//! | `saddle.opt` | `saddle` from the given guess |
//! | `path` | `irc` at the converged saddle |
//! | `path.forward.opt`, `path.reverse.opt` | `optimize` from each end of the path |
//! | `<role>.freq` | `frequencies` at each converged structure |
//! | `<role>.<name>` | `energy` at each, for every single point named |
//! | `<role>.quantum` | `resource` at each, when `quantum` is given |
//! | `barrier.equilibrium`, `barrier.rate` | the answers, through a network |
//!
//! # A saddle that does not connect is not a barrier
//!
//! A converged saddle says nothing about which minima it lies between. The
//! path is followed and each end relaxed, and a relaxed end *is* a minimum
//! when no interatomic distance differs from that minimum's by more than
//! `connection_tolerance` — a comparison that needs no alignment and does
//! not see a rigid motion. Unless one end is the reactant and the other the
//! product, the answers and the quantum estimates are not run: their steps
//! are recorded as blocked, the report says which minimum each end reached,
//! and no barrier is stated.
//!
//! # One active space
//!
//! The three estimates carry one active-space request — the saddle's and
//! the product's steps read the reactant's — and one set of settings: the
//! same basis, precision, encoding and factorization threshold. The report
//! asserts all of it from the steps as they ran, including that the
//! selected spaces have one size, and measures whether they are one space
//! ([`overlap`]). A request that states different sizes for different
//! structures is refused before anything runs.
//!
//! # One budget
//!
//! Each difference — the forward barrier, the reverse barrier, the reaction
//! energy — has one budget composed by [`budget`] from the two structures'
//! terms. Which terms enter as one shared source, and on what evidence:
//!
//! - **Basis-set incompleteness**: shared. The three Hamiltonians are built
//!   in one basis on the same atoms, and the term is the one-sided residual
//!   of the same extrapolation at each; the error of a difference is the
//!   difference of the two.
//! - **Active-space truncation**: shared when the two structures' spaces
//!   have one size and one selection rule *and* their measured overlap
//!   reaches the threshold; the term at each is then an estimate of the same
//!   discarded correlation, and the difference of the two is what the
//!   barrier is missing. Without that evidence it is independent.
//! - **Factorization**: independent. The term bounds a magnitude at each
//!   structure and the signs are unknown.
//! - **Phase-estimation precision**: independent. Each is its own run.
//!
//! The same composition with nothing shared is reported beside it.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, TermKind};
use qemicore_common::schema::graph::{
    ActiveConsistency, BarrierResult, ClassicalProfile, DifferenceResources, EncodingTotals,
    NetworkReaction, NetworkSpec, NetworkSpecies, PathConnection, PathEnd, QuantumBarrier,
    QuantumDifference, QuantumPoint, StationaryPoint, StationarySpec, StepMolecule, StepSpec,
    SubspaceOverlap,
};
use qemicore_common::schema::job::{JobSpec, TaskSpec};
use qemicore_common::schema::result::{AnswerValue, CalcResult, ResourceInfo};
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Quantity, Source, linear};

use crate::graph::{Session, invalid, valid_name};

pub mod budget;
pub mod overlap;

/// The three structures, in the order every table lists them.
pub const ROLES: [&str; 3] = ["reactant", "saddle", "product"];

/// `connection_tolerance` when the request gives none, in Bohr.
pub const DEFAULT_CONNECTION_TOLERANCE: f64 = 0.05;

/// The name of the reaction the workflow's network carries.
pub const REACTION: &str = "barrier";

/// The barrier workflow as bound to steps.
#[derive(Debug, Clone)]
pub(crate) struct Bound {
    tolerance: f64,
    threshold: f64,
    sharing: Vec<TermKind>,
    combination: Combination,
    single_points: Vec<String>,
    quantum: bool,
}

fn field(member: &str) -> String {
    if member.is_empty() {
        "stationary".into()
    } else {
        format!("stationary.{member}")
    }
}

fn optimization(role: &str) -> String {
    format!("{role}.opt")
}

fn frequencies(role: &str) -> String {
    format!("{role}.freq")
}

fn quantum(role: &str) -> String {
    format!("{role}.quantum")
}

const PATH: &str = "path";

fn path_end(direction: &str) -> String {
    format!("{PATH}.{direction}.opt")
}

fn task(prop: &str) -> TaskSpec {
    TaskSpec {
        prop: prop.to_owned(),
        ..TaskSpec::default()
    }
}

/// The molecule a role starts from, parsed, for the checks that need atoms.
fn parsed(role: &str, mol: &StepMolecule) -> Result<qemicore_mol::Molecule> {
    let geom = mol
        .geom
        .as_ref()
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| {
            invalid(
                field(role),
                format!("the {role} needs a starting structure in `geom`"),
            )
        })?;
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
    job.mol.geom.clone_from(geom);
    job.mol.charge = mol.charge.unwrap_or(0);
    job.mol.mult = mol.mult.unwrap_or(1);
    job.mol.format.clone_from(&mol.format);
    crate::settings::molecule_of(&job).map_err(|error| {
        invalid(
            field(role),
            format!("the {role}'s structure does not parse: {error}"),
        )
    })
}

fn check_quantum(request: &StationarySpec) -> Result<f64> {
    let Some(quantum) = &request.quantum else {
        return Ok(overlap::DEFAULT_THRESHOLD);
    };
    let common = &quantum.active_space;
    for (role, own) in &quantum.active_space_at {
        if !ROLES.contains(&role.as_str()) {
            return Err(invalid(
                field("quantum.active_space_at"),
                format!("{role:?} is not a structure of the workflow: reactant, saddle, product"),
            ));
        }
        let selection = |space: &qemicore_common::schema::job::ActiveSpaceSpec| {
            space
                .selection
                .clone()
                .unwrap_or_else(|| "window".into())
                .to_ascii_lowercase()
        };
        if (own.electrons, own.orbitals) != (common.electrons, common.orbitals)
            || selection(own) != selection(common)
        {
            return Err(invalid(
                field(&format!("quantum.active_space_at.{role}")),
                format!(
                    "the {role}'s active space is ({}, {}) by {:?} and the common one is \
                     ({}, {}) by {:?}: an energy difference between two estimates needs one \
                     active space, the same size chosen by the same rule at every structure",
                    own.electrons,
                    own.orbitals,
                    selection(own),
                    common.electrons,
                    common.orbitals,
                    selection(common)
                ),
            ));
        }
    }
    let threshold = quantum
        .overlap_threshold
        .unwrap_or(overlap::DEFAULT_THRESHOLD);
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(invalid(
            field("quantum.overlap_threshold"),
            format!(
                "a singular value of an overlap between orthonormal sets lies in (0, 1]; got \
                 {threshold}"
            ),
        ));
    }
    Ok(threshold)
}

/// The workflow's name, its three structures and its tolerance, checked.
fn check_structures(request: &StationarySpec) -> Result<f64> {
    if request.workflow != "barrier" {
        return Err(invalid(
            field("workflow"),
            format!(
                "the workflow offered is \"barrier\"; got {:?}",
                request.workflow
            ),
        ));
    }
    let reactant = parsed(ROLES[0], &request.reactant)?;
    for (role, start) in [(ROLES[1], &request.saddle), (ROLES[2], &request.product)] {
        let molecule = parsed(role, start)?;
        let same_atoms = molecule.atoms.len() == reactant.atoms.len()
            && molecule
                .atoms
                .iter()
                .zip(&reactant.atoms)
                .all(|(a, b)| a.z == b.z);
        if !same_atoms
            || molecule.charge != reactant.charge
            || molecule.multiplicity != reactant.multiplicity
        {
            return Err(invalid(
                field(role),
                format!(
                    "the {role} must list the reactant's atoms in the reactant's order, with \
                     its charge and multiplicity: the path is followed atom by atom, and the \
                     relaxed ends are matched to the minima distance by distance"
                ),
            ));
        }
    }
    let tolerance = request
        .connection_tolerance
        .unwrap_or(DEFAULT_CONNECTION_TOLERANCE);
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(invalid(
            field("connection_tolerance"),
            format!("a positive distance in Bohr; got {tolerance}"),
        ));
    }
    Ok(tolerance)
}

/// The classical path: the searches, the frequencies, the reaction path and
/// its two relaxed ends.
fn geometry_steps(request: &StationarySpec, steps: &mut Vec<StepSpec>) {
    let level = request.level.clone().unwrap_or_default();
    let leveled = |name: String, prop: &str| StepSpec {
        name,
        task: task(prop),
        method: level.method.clone(),
        engine: level.engine.clone(),
        ..StepSpec::default()
    };
    let starts = [&request.reactant, &request.saddle, &request.product];
    for (role, start) in ROLES.iter().zip(starts) {
        steps.push(StepSpec {
            mol: Some(start.clone()),
            ..leveled(
                optimization(role),
                if *role == "saddle" {
                    "saddle"
                } else {
                    "optimize"
                },
            )
        });
        steps.push(StepSpec {
            geometry_from: Some(optimization(role)),
            ..leveled(frequencies(role), "frequencies")
        });
    }
    steps.push(StepSpec {
        geometry_from: Some(optimization("saddle")),
        ..leveled(PATH.to_owned(), "irc")
    });
    for direction in ["forward", "reverse"] {
        steps.push(StepSpec {
            geometry_from: Some(format!("{PATH}:{direction}")),
            ..leveled(path_end(direction), "optimize")
        });
    }
}

/// One `energy` step at each structure for every single point named.
fn single_point_steps(request: &StationarySpec, steps: &mut Vec<StepSpec>) -> Result<Vec<String>> {
    let mut names = Vec::with_capacity(request.single_points.len());
    for single in &request.single_points {
        if !valid_name(&single.name)
            || names.contains(&single.name)
            || matches!(single.name.as_str(), "opt" | "freq" | "quantum")
        {
            return Err(invalid(
                field("single_points"),
                format!(
                    "{:?} is not a usable single-point name: letters, digits, `_`, `-`, `.` \
                     or `+`, each once, and not opt, freq or quantum",
                    single.name
                ),
            ));
        }
        names.push(single.name.clone());
        for role in ROLES {
            steps.push(StepSpec {
                name: format!("{role}.{}", single.name),
                geometry_from: Some(optimization(role)),
                task: task("energy"),
                method: Some(single.method.clone()),
                engine: single.engine.clone(),
                ..StepSpec::default()
            });
        }
    }
    Ok(names)
}

/// One `resource` step at each structure, the saddle's and the product's
/// reading the reactant's active-space request unless they state their own.
fn quantum_steps(request: &StationarySpec, steps: &mut Vec<StepSpec>) {
    let Some(wanted) = &request.quantum else {
        return;
    };
    let level = wanted
        .level
        .clone()
        .or_else(|| request.level.clone())
        .unwrap_or_default();
    for role in ROLES {
        let own = wanted.active_space_at.get(role);
        let first = role == ROLES[0];
        steps.push(StepSpec {
            name: quantum(role),
            geometry_from: Some(optimization(role)),
            active_space_from: (!first && own.is_none()).then(|| quantum(ROLES[0])),
            task: TaskSpec {
                prop: "resource".into(),
                precision: wanted.precision,
                encoding: wanted.encoding.clone(),
                force_cost: wanted.force_cost.clone(),
                active_space: match (first, own) {
                    (_, Some(own)) => Some(own.clone()),
                    (true, None) => Some(wanted.active_space.clone()),
                    (false, None) => None,
                },
                ..TaskSpec::default()
            },
            method: level.method.clone(),
            engine: level.engine.clone(),
            ..StepSpec::default()
        });
    }
}

/// The network that carries the workflow's answers: three species bound to
/// the frequency steps and one reaction through the saddle.
fn network_of(request: &StationarySpec) -> NetworkSpec {
    let species = |role: &str| NetworkSpecies {
        name: role.to_owned(),
        saddle: role == "saddle",
        mol: None,
        frequencies: Some(frequencies(role)),
        energy: None,
    };
    NetworkSpec {
        species: ROLES.iter().map(|role| species(role)).collect(),
        reactions: vec![NetworkReaction {
            name: REACTION.to_owned(),
            reactants: vec![ROLES[0].to_owned()],
            products: vec![ROLES[2].to_owned()],
            saddle: Some(ROLES[1].to_owned()),
            tunnelling: request.tunnelling.clone(),
            ..NetworkReaction::default()
        }],
        error_sharing: request.error_sharing.clone(),
        combination: request.combination.clone(),
        ..NetworkSpec::default()
    }
}

/// Write the workflow as steps and as the network that carries its answers.
///
/// # Errors
/// [`QError::InvalidInput`], naming the member, for a workflow other than
/// `barrier`, a structure that is missing or does not parse, three
/// structures that are not the same atoms in the same order with one charge
/// and multiplicity, a tolerance or threshold out of range, a single-point
/// name that is malformed or repeated, and active-space requests of
/// different sizes or selection rules.
pub(crate) fn expand(request: &StationarySpec) -> Result<(Vec<StepSpec>, NetworkSpec, Bound)> {
    let tolerance = check_structures(request)?;
    let threshold = check_quantum(request)?;
    let mut steps = Vec::new();
    geometry_steps(request, &mut steps);
    let single_points = single_point_steps(request, &mut steps)?;
    quantum_steps(request, &mut steps);
    let network = network_of(request);
    // The network parses the sharing and the combination; read them from it
    // so the classical profiles use the same two.
    let (_, bound_network) = crate::network::expand(&network)?;
    Ok((
        steps,
        network,
        Bound {
            tolerance,
            threshold,
            sharing: bound_network.sharing().to_vec(),
            combination: bound_network.combination(),
            single_points,
            quantum: request.quantum.is_some(),
        },
    ))
}

/// Whether a step of the workflow belongs to the classical path that is run
/// before the saddle's connection is judged: everything but the answers and
/// the quantum estimates.
pub(crate) fn is_classical(name: &str) -> bool {
    !(name.starts_with(&format!("{REACTION}.")) || name.ends_with(".quantum"))
}

/// Largest difference between any interatomic distance of two structures.
fn deviation(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let distance = |points: &[[f64; 3]], i: usize, j: usize| {
        (0..3)
            .map(|axis| (points[i][axis] - points[j][axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut worst = 0.0_f64;
    for i in 0..a.len() {
        for j in 0..i {
            worst = worst.max((distance(a, i, j) - distance(b, i, j)).abs());
        }
    }
    worst
}

/// Whether the saddle connects the two minima, from the path and its two
/// relaxed ends. `None` when a step the judgement reads did not finish.
pub(crate) fn connection(bound: &Bound, session: &Session<'_>) -> Result<Option<PathConnection>> {
    let needed = [
        optimization(ROLES[0]),
        optimization(ROLES[2]),
        PATH.to_owned(),
        path_end("forward"),
        path_end("reverse"),
    ];
    if needed.iter().any(|step| !session.done.has(step)) {
        return Ok(None);
    }
    let structure = |step: &str| -> Result<&[[f64; 3]]> {
        session
            .done
            .result(step)?
            .opt
            .as_ref()
            .map(|block| block.geometry.as_slice())
            .ok_or_else(|| QError::Internal {
                location: "stationary::connection".into(),
                message: format!("step {step:?} finished without an optimised structure"),
            })
    };
    let (reactant, product) = (structure(&needed[0])?, structure(&needed[1])?);
    let path = session.done.result(PATH)?;
    let ends_differ = path.irc.as_ref().is_some_and(|block| block.connects);
    let mut ends = Vec::with_capacity(2);
    for direction in ["forward", "reverse"] {
        let step = path_end(direction);
        let relaxed = structure(&step)?;
        let (from_reactant, from_product) =
            (deviation(relaxed, reactant), deviation(relaxed, product));
        let matches = match (
            from_reactant <= bound.tolerance,
            from_product <= bound.tolerance,
        ) {
            (true, true) => Some("reactant, product".to_owned()),
            (true, false) => Some("reactant".to_owned()),
            (false, true) => Some("product".to_owned()),
            (false, false) => None,
        };
        ends.push(PathEnd {
            direction: direction.to_owned(),
            energy: session.done.result(&step)?.energy.total,
            step,
            deviation_from_reactant: from_reactant,
            deviation_from_product: from_product,
            matches,
        });
    }
    let reaches = |end: &PathEnd, role: &str| {
        end.matches
            .as_deref()
            .is_some_and(|found| found.split(", ").any(|name| name == role))
    };
    let assigned = (reaches(&ends[0], "reactant") && reaches(&ends[1], "product"))
        || (reaches(&ends[0], "product") && reaches(&ends[1], "reactant"));
    let connects = assigned && ends_differ;
    let describe = |end: &PathEnd| {
        end.matches.as_deref().map_or_else(
            || "neither minimum".to_owned(),
            |role| format!("the {role}"),
        )
    };
    let statement = if connects {
        format!(
            "The saddle connects the two minima: followed from it and relaxed, the path's \
             forward end is {} and its reverse end is {}, every interatomic distance within \
             {} bohr.",
            describe(&ends[0]),
            describe(&ends[1]),
            bound.tolerance
        )
    } else if !ends_differ {
        "The saddle does NOT connect the two minima: the path's two ends coincide, so it slid \
         off one side of the starting structure and back."
            .to_owned()
    } else {
        format!(
            "The saddle does NOT connect the reactant to the product: followed from it and \
             relaxed, the path's forward end is {} and its reverse end is {} (tolerance {} \
             bohr on every interatomic distance).",
            describe(&ends[0]),
            describe(&ends[1]),
            bound.tolerance
        )
    };
    Ok(Some(PathConnection {
        step: PATH.to_owned(),
        tolerance: bound.tolerance,
        ends_differ,
        ends,
        connects,
        statement,
    }))
}

fn tag(kind: TermKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{kind:?}"))
}

/// A step's total energy with its budget's terms as sources: one identity
/// per kind and level for the kinds the request shares, the step's own
/// otherwise.
fn energy_quantity(
    bound: &Bound,
    session: &Session<'_>,
    role: &str,
    step: &str,
) -> Result<Quantity> {
    let result = session.done.result(step)?;
    let level = crate::graph::level_id(session.done.canonical(step)?)?;
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let sources = result
        .unc
        .terms
        .iter()
        .map(|term| {
            let base = if bound.sharing.contains(&term.kind) {
                format!("{}@{level}", tag(term.kind))
            } else {
                format!("{role}/{}", tag(term.kind))
            };
            let occurrence = seen.entry(base.clone()).or_insert(0);
            *occurrence += 1;
            let id = if *occurrence == 1 {
                base
            } else {
                format!("{base}#{occurrence}")
            };
            Source::from_term(id, term)
        })
        .collect();
    Ok(Quantity {
        label: role.to_owned(),
        value: result.energy.total,
        sources,
        omitted: result.unc.omitted.clone(),
    })
}

fn profile(
    ctx: &Ctx,
    bound: &Bound,
    session: &Session<'_>,
    name: &str,
    steps: &[String; 3],
) -> Result<ClassicalProfile> {
    let quantities = [
        energy_quantity(bound, session, ROLES[0], &steps[0])?,
        energy_quantity(bound, session, ROLES[1], &steps[1])?,
        energy_quantity(bound, session, ROLES[2], &steps[2])?,
    ];
    let between = |label: &str, upper: usize, lower: usize| -> Result<AnswerValue> {
        let found = linear::run(
            ctx,
            label,
            &[(1.0, &quantities[upper]), (-1.0, &quantities[lower])],
            0.0,
            bound.combination,
        )?;
        Ok(AnswerValue {
            label: label.to_owned(),
            value: found.value,
            minus: found.minus,
            plus: found.plus,
            units: "Eh".to_owned(),
        })
    };
    Ok(ClassicalProfile {
        name: name.to_owned(),
        level: session.done.result(&steps[0])?.plan.level.clone(),
        steps: steps.to_vec(),
        forward_barrier: between("forward barrier", 1, 0)?,
        reverse_barrier: between("reverse barrier", 1, 2)?,
        reaction_energy: between("reaction energy", 2, 0)?,
    })
}

fn points(session: &Session<'_>) -> Result<Vec<StationaryPoint>> {
    let mut out = Vec::with_capacity(3);
    for role in ROLES {
        let (optimized, vibrations) = (optimization(role), frequencies(role));
        if !(session.done.has(&optimized) && session.done.has(&vibrations)) {
            return Ok(Vec::new());
        }
        let structure = session.done.result(&optimized)?;
        let block = structure.opt.as_ref().ok_or_else(|| QError::Internal {
            location: "stationary::points".into(),
            message: format!("step {optimized:?} finished without an optimised structure"),
        })?;
        let modes = session.done.result(&vibrations)?;
        out.push(StationaryPoint {
            role: role.to_owned(),
            optimization_step: optimized,
            frequencies_step: vibrations,
            energy: modes.energy.total,
            imaginary_modes: modes
                .freq
                .as_ref()
                .map(|f| f.imaginary)
                .or_else(|| modes.freq_analytic.as_ref().map(|f| f.imaginary))
                .unwrap_or(0),
            symbols: block.symbols.clone(),
            geometry: block.geometry.clone(),
        });
    }
    Ok(out)
}

fn resource_of<'s>(
    session: &'s Session<'_>,
    role: &str,
) -> Result<(&'s CalcResult, &'s ResourceInfo)> {
    let result = session.done.result(&quantum(role))?;
    let info = result.resource.as_ref().ok_or_else(|| QError::Internal {
        location: "stationary::quantum".into(),
        message: format!("the {role}'s resource step finished without an estimate"),
    })?;
    Ok((result, info))
}

fn quantum_point(session: &Session<'_>, role: &str) -> Result<QuantumPoint> {
    let (result, info) = resource_of(session, role)?;
    let space = info.active_space.as_ref().ok_or_else(|| QError::Internal {
        location: "stationary::quantum".into(),
        message: format!("the {role}'s estimate carries no active space"),
    })?;
    let budget = info.budget.as_ref();
    Ok(QuantumPoint {
        role: role.to_owned(),
        step: quantum(role),
        run_id: result.run.id.clone(),
        electrons: space.electrons,
        orbitals: space.orbitals,
        selection: space.selection.clone(),
        system_qubits: info.system_qubits,
        lambda: info.lambda,
        precision: info.precision,
        queries: info.queries,
        physical_qubits: info.physical_qubits,
        seconds: info.seconds,
        encodings: info
            .encodings
            .iter()
            .map(|encoding| EncodingTotals {
                encoding: encoding.encoding.clone(),
                toffolis: encoding.toffolis,
                logical_qubits: encoding.logical_qubits,
                physical_qubits: encoding.physical_qubits,
                seconds: encoding.seconds,
            })
            .collect(),
        terms: budget.map_or_else(Vec::new, |b| b.terms.clone()),
        omitted: budget.map_or_else(|| info.budget_omits.clone(), |b| b.omitted.clone()),
        force_cost: info.force_cost.clone(),
    })
}

/// The resources of the estimations a set of structures requires.
fn resources(points: &[&QuantumPoint]) -> DifferenceResources {
    let mut toffolis: BTreeMap<String, u64> = BTreeMap::new();
    let shared_encodings: Vec<&str> = points.first().map_or_else(Vec::new, |first| {
        first
            .encodings
            .iter()
            .map(|e| e.encoding.as_str())
            .filter(|name| {
                points
                    .iter()
                    .all(|p| p.encodings.iter().any(|e| e.encoding == *name))
            })
            .collect()
    });
    for name in shared_encodings {
        toffolis.insert(
            name.to_owned(),
            points
                .iter()
                .flat_map(|p| p.encodings.iter().filter(|e| e.encoding == name))
                .fold(0_u64, |sum, e| sum.saturating_add(e.toffolis)),
        );
    }
    DifferenceResources {
        estimations: points.len(),
        system_qubits: points.iter().map(|p| p.system_qubits).max().unwrap_or(0),
        physical_qubits: points.iter().map(|p| p.physical_qubits).max().unwrap_or(0),
        queries: points.iter().map(|p| p.queries).sum(),
        seconds: points.iter().map(|p| p.seconds).sum(),
        toffolis,
        rule: "One phase estimation per structure, run one after another on one device: \
               qubits are the largest of them, queries, Toffolis and runtime their sums. Plain \
               arithmetic on the per-structure estimates."
            .to_owned(),
    }
}

/// What must be equal across the three resource jobs for their estimates to
/// be of one Hamiltonian family, read from the jobs as they were resolved.
fn settings_agree(session: &Session<'_>) -> Result<(String, Option<f64>)> {
    let first = session.done.canonical(&quantum(ROLES[0]))?;
    for role in &ROLES[1..] {
        let other = session.done.canonical(&quantum(role))?;
        let mut tasks = (first.task.clone(), other.task.clone());
        // The request itself may differ where the workflow allows it; the
        // selected sizes are compared from the results.
        tasks.0.active_space = None;
        tasks.1.active_space = None;
        if first.method != other.method || first.engine != other.engine || tasks.0 != tasks.1 {
            return Err(QError::Internal {
                location: "stationary::settings".into(),
                message: format!(
                    "the reactant's and the {role}'s resource jobs resolved to different \
                     settings; the workflow writes them from one request"
                ),
            });
        }
    }
    Ok((
        crate::settings::largest_rung(&first.method.basis),
        first.engine.cholesky_threshold,
    ))
}

/// Whether the three estimates are over one active space: its size and
/// rule, as the first reports them, and the measured overlaps.
fn consistency(
    ctx: &Ctx,
    bound: &Bound,
    session: &Session<'_>,
    first: &QuantumPoint,
) -> Result<ActiveConsistency> {
    let mut overlaps = Vec::with_capacity(2);
    let mut unmeasured = None;
    for (from, to) in [(0, 1), (1, 2)] {
        let measured = overlap::run(
            ctx,
            session.done.canonical(&quantum(ROLES[from]))?,
            session.done.canonical(&quantum(ROLES[to]))?,
        );
        match measured {
            Ok(singular_values) => {
                let smallest = singular_values.last().copied().unwrap_or(0.0);
                overlaps.push(SubspaceOverlap {
                    from: ROLES[from].to_owned(),
                    to: ROLES[to].to_owned(),
                    singular_values,
                    smallest,
                    corresponds: smallest >= bound.threshold,
                });
            }
            Err(error @ QError::Cancelled { .. }) => return Err(error),
            Err(error) => unmeasured = Some(format!("{}: {error}", error.code())),
        }
    }
    Ok(ActiveConsistency {
        electrons: first.electrons,
        orbitals: first.orbitals,
        selection: first.selection.clone(),
        threshold: bound.threshold,
        corresponds: overlaps.len() == 2 && overlaps.iter().all(|o| o.corresponds),
        rule: match &unmeasured {
            None => overlap::RULE.to_owned(),
            Some(why) => format!(
                "{} An overlap was NOT measured ({why}), so the active-space terms are entered \
                 as independent.",
                overlap::RULE
            ),
        },
        overlaps,
    })
}

/// The three differences, each with its one budget and the estimations it
/// requires.
fn differences(
    ctx: &Ctx,
    bound: &Bound,
    estimated: &[QuantumPoint; 3],
    space: &ActiveConsistency,
    basis: &str,
) -> Result<Vec<QuantumDifference>> {
    let pair = |a: usize, b: usize| {
        space
            .overlaps
            .iter()
            .any(|o| o.from == ROLES[a] && o.to == ROLES[b] && o.corresponds)
    };
    let (first_pair, second_pair) = (pair(0, 1), pair(1, 2));
    let mut out = Vec::with_capacity(3);
    for (label, upper, lower, one_space) in [
        ("forward_barrier", 1, 0, first_pair),
        ("reverse_barrier", 1, 2, second_pair),
        ("reaction_energy", 2, 0, first_pair && second_pair),
    ] {
        let mut shared = vec![budget::Shared {
            kind: TermKind::Basis,
            evidence: format!(
                "both Hamiltonians are built in {basis} on the same atoms, and the term is \
                 the one-sided residual of the same extrapolation at each"
            ),
        }];
        if one_space {
            shared.push(budget::Shared {
                kind: TermKind::ActiveSpace,
                evidence: format!(
                    "one active space, ({}, {}) by {:?}, whose overlap between the structures \
                     reaches the threshold {}: the term at each estimates the same discarded \
                     correlation",
                    space.electrons, space.orbitals, space.selection, bound.threshold
                ),
            });
        }
        let side = |index: usize| budget::Side {
            role: ROLES[index],
            terms: &estimated[index].terms,
            omitted: &estimated[index].omitted,
        };
        out.push(QuantumDifference {
            label: label.to_owned(),
            upper: ROLES[upper].to_owned(),
            lower: ROLES[lower].to_owned(),
            budget: budget::run(ctx, side(upper), side(lower), &shared, bound.combination)?,
            resources: resources(&[&estimated[upper], &estimated[lower]]),
        });
    }
    Ok(out)
}

/// The reaction-level quantum estimate, or why there is none.
fn quantum_report(
    ctx: &Ctx,
    bound: &Bound,
    session: &Session<'_>,
) -> Result<std::result::Result<QuantumBarrier, String>> {
    let mut blocked: Vec<String> = ROLES
        .iter()
        .flat_map(|role| session.blockers(&quantum(role)))
        .collect();
    blocked.sort();
    blocked.dedup();
    if !blocked.is_empty() {
        return Ok(Err(format!(
            "a resource estimate did not finish: blocked by {}",
            blocked.join(", ")
        )));
    }
    let estimated = [
        quantum_point(session, ROLES[0])?,
        quantum_point(session, ROLES[1])?,
        quantum_point(session, ROLES[2])?,
    ];
    let first = &estimated[0];
    if let Some(other) = estimated.iter().find(|p| {
        (p.electrons, p.orbitals, p.selection.as_str())
            != (first.electrons, first.orbitals, first.selection.as_str())
    }) {
        return Ok(Err(format!(
            "the selected active spaces differ: ({}, {}) by {:?} at the reactant and ({}, {}) \
             by {:?} at the {}. A selection that sizes itself chose differently at different \
             structures, and an energy difference needs one space: name a fixed size",
            first.electrons,
            first.orbitals,
            first.selection,
            other.electrons,
            other.orbitals,
            other.selection,
            other.role
        )));
    }
    let (basis, cholesky_threshold) = settings_agree(session)?;
    let active_space = consistency(ctx, bound, session, &estimated[0])?;
    let differences = differences(ctx, bound, &estimated, &active_space, &basis)?;
    Ok(Ok(QuantumBarrier {
        active_space,
        basis,
        cholesky_threshold,
        profile_resources: resources(&estimated.iter().collect::<Vec<_>>()),
        points: estimated.to_vec(),
        differences,
    }))
}

/// The workflow's report, from a graph that has been run.
///
/// # Errors
/// Cancellation, and whatever the interval arithmetic refuses.
pub(crate) fn report(
    ctx: &Ctx,
    bound: &Bound,
    session: &Session<'_>,
    connection: Option<PathConnection>,
) -> Result<BarrierResult> {
    ctx.check_cancelled()?;
    let mut result = BarrierResult {
        workflow: "barrier".to_owned(),
        points: points(session)?,
        connection,
        classical: Vec::new(),
        reaction: None,
        quantum: None,
        quantum_withheld: None,
        withheld: None,
    };
    match &result.connection {
        None => {
            result.withheld = Some(
                "the reaction path was not followed to both relaxed ends — a geometry step \
                 failed — so whether the saddle connects the two minima is not known, and a \
                 barrier between structures that are not known to be connected is not stated"
                    .to_owned(),
            );
            return Ok(result);
        }
        Some(found) if !found.connects => {
            result.withheld = Some(format!(
                "{} A barrier between structures the saddle does not connect is not stated, \
                 and the answers and quantum estimates were not run.",
                found.statement
            ));
            return Ok(result);
        }
        Some(_) => {}
    }
    let geometry_steps = [
        frequencies(ROLES[0]),
        frequencies(ROLES[1]),
        frequencies(ROLES[2]),
    ];
    if geometry_steps.iter().all(|step| session.done.has(step)) {
        result
            .classical
            .push(profile(ctx, bound, session, "geometry", &geometry_steps)?);
        result.reaction = Some(REACTION.to_owned());
    }
    for name in &bound.single_points {
        let steps = [
            format!("{}.{name}", ROLES[0]),
            format!("{}.{name}", ROLES[1]),
            format!("{}.{name}", ROLES[2]),
        ];
        if steps.iter().all(|step| session.done.has(step)) {
            result
                .classical
                .push(profile(ctx, bound, session, name, &steps)?);
        }
    }
    if bound.quantum {
        match quantum_report(ctx, bound, session)? {
            Ok(found) => result.quantum = Some(found),
            Err(why) => result.quantum_withheld = Some(why),
        }
    }
    Ok(result)
}

/// What the capabilities document says of the barrier workflow.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "workflow": "barrier",
        "inputs": "reactant, product and a saddle guess, the same atoms in the same order",
        "steps": "optimize x2, saddle, irc, optimize of each path end, frequencies x3, an \
                  energy x3 per named single point, a resource x3 when quantum is given, and \
                  the equilibrium and rate answers",
        "connection_tolerance_default_bohr": DEFAULT_CONNECTION_TOLERANCE,
        "connection": "a relaxed path end is a minimum when no interatomic distance differs \
                       by more than the tolerance; a saddle that does not connect the reactant \
                       to the product blocks the answers and the quantum estimates",
        "overlap_threshold_default": overlap::DEFAULT_THRESHOLD,
        "overlap": overlap::RULE,
        "budget_sharing": {
            "basis": "shared: one basis on the same atoms",
            "active_space": "shared when sizes, selection and measured overlap agree; \
                             independent otherwise",
            "factorization": "independent: a bound on a magnitude, signs unknown",
            "qpe_precision": "independent: each estimation is its own run",
        },
        "saddle_guess": "required: the saddle search starts from a structure, and none is \
                         derived from the two minima",
    })
}
