//! `method.basis_adapt` and `method.basis_definition`: a basis set
//! re-contracted for the job's molecule, and a basis set given by its text.
//!
//! A job naming `method.basis_adapt` is two calculations. The first
//! ([`prepare`]) re-contracts the job's vendored set for its molecule by
//! minimising the closed-shell Hartree–Fock energy over the contraction
//! coefficients (`qemicore_scf::basis_adapt`) — or, with
//! `basis_adapt.objective = "mp2"`, contracts it to the molecule's MP2
//! natural functions (`qemicore_corr::basis_natural`). The second is the job itself,
//! rewritten to run in the adapted set: `method.basis` becomes the name the
//! adapted set's content determines, `method.basis_definition` carries its
//! text, and `basis_adapt` is gone. The result therefore echoes a job that is
//! complete by itself — running it again reproduces the result without
//! repeating the adaptation — and reports what the adaptation did under
//! `basis_adaptation`.
//!
//! [`admit`] is what makes a set given by its text reachable: it verifies the
//! document, checks that `method.basis` is the name its content determines,
//! and registers it with the basis library, whose every lookup then finds it
//! by that name. It is called wherever a job is first read.

use qemicore_basis::auto::adapt::BlockReport;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{BasisAdaptObjective, JobSpec};
use qemicore_common::schema::result::{
    BasisAdaptationBlock, BasisAdaptationCorrelated, BasisAdaptationInfo, BasisAdaptationShared,
    BasisAdaptationSpecies,
};
use qemicore_common::{QError, Result};
use qemicore_corr::basis_natural;
use qemicore_ints::MdEngine;
use qemicore_scf::basis_adapt::{
    self, DEFAULT_MAX_EXPONENT_ITERATIONS, DEFAULT_MAX_ITERATIONS, DEFAULT_TOLERANCE, Options,
};

/// Largest iteration limit a job may ask for.
pub(crate) const MAX_ITERATIONS: u32 = 1000;

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// Register the set a job gives by its text, after checking that the job
/// names it by the name its content determines. A job without
/// `method.basis_definition` passes untouched.
///
/// # Errors
/// [`QError::InvalidInput`] for a document that is malformed or whose
/// recorded hash is not that of its content, and for a `method.basis` that
/// is not the document's name.
pub(crate) fn admit(spec: &JobSpec) -> Result<()> {
    let Some(text) = spec.method.basis_definition.as_deref() else {
        return Ok(());
    };
    let name = qemicore_basis::library::derived_name(text).map_err(|e| {
        invalid(
            "method.basis_definition",
            format!("the document is not a verified basis file: {e}"),
        )
    })?;
    if !spec.method.basis.trim().eq_ignore_ascii_case(&name) {
        return Err(invalid(
            "method.basis",
            format!(
                "method.basis_definition is the set {name}; method.basis must name it, and \
                 names {:?}",
                spec.method.basis
            ),
        ));
    }
    qemicore_basis::library::register_derived(text)?;
    Ok(())
}

/// The tolerance and iteration limit of a job's adaptation, defaults filled.
fn options(spec: &JobSpec) -> Result<Option<Options>> {
    let Some(block) = &spec.method.basis_adapt else {
        return Ok(None);
    };
    let tolerance = block.tolerance.unwrap_or(DEFAULT_TOLERANCE);
    if !(tolerance.is_finite() && (1e-10..=1e-2).contains(&tolerance)) {
        return Err(invalid(
            "method.basis_adapt.tolerance",
            format!("{tolerance} Eh is outside [1e-10, 1e-2]"),
        ));
    }
    let max_iterations = block
        .max_iterations
        .unwrap_or_else(|| u32::try_from(DEFAULT_MAX_ITERATIONS).unwrap_or(MAX_ITERATIONS));
    if !(1..=MAX_ITERATIONS).contains(&max_iterations) {
        return Err(invalid(
            "method.basis_adapt.max_iterations",
            format!("{max_iterations} is outside 1..={MAX_ITERATIONS}"),
        ));
    }
    let exponents = block.exponents.unwrap_or(false);
    if block.max_exponent_iterations.is_some() && !exponents {
        return Err(invalid(
            "method.basis_adapt.max_exponent_iterations",
            "the limit on moves of the exponents is read only with `exponents: true`",
        ));
    }
    let max_exponent_iterations = block.max_exponent_iterations.unwrap_or_else(|| {
        u32::try_from(DEFAULT_MAX_EXPONENT_ITERATIONS).unwrap_or(MAX_ITERATIONS)
    });
    if !(1..=MAX_ITERATIONS).contains(&max_exponent_iterations) {
        return Err(invalid(
            "method.basis_adapt.max_exponent_iterations",
            format!("{max_exponent_iterations} is outside 1..={MAX_ITERATIONS}"),
        ));
    }
    Ok(Some(Options {
        tolerance,
        max_iterations: max_iterations as usize,
        primitive_bound: true,
        exponents,
        max_exponent_iterations: max_exponent_iterations as usize,
        ..Options::default()
    }))
}

/// What a job asking for an adaptation may not also ask for, each named.
fn refuse_combinations(spec: &JobSpec) -> Result<()> {
    let refuse = |message: &str| Err(invalid("method.basis_adapt", message));
    if spec.method.basis_definition.is_some() {
        return refuse(
            "method.basis_definition already gives the set by its text; an adaptation starts \
             from a vendored set",
        );
    }
    if spec.cell.is_some() {
        return refuse("the adaptation is for molecules; a periodic job is not adapted");
    }
    if spec.task.target.is_some() || spec.task.budget.is_some() {
        return refuse(
            "an accuracy target lets the engine choose the basis set; an adaptation starts \
             from the one the job names",
        );
    }
    if spec.method.basis.contains('[') {
        return refuse(
            "a basis ladder runs several sets; adapt one set, or extrapolate the published ones",
        );
    }
    if qemicore_basis::library::is_derived_name(&spec.method.basis) {
        return refuse("the set named is already an adapted one");
    }
    if let Some(block) = &spec.method.basis_adapt
        && block.objective == Some(BasisAdaptObjective::Mp2)
        && block.exponents == Some(true)
    {
        return Err(invalid(
            "method.basis_adapt.exponents",
            "the MP2 objective contracts the published primitives; it does not move exponents",
        ));
    }
    if let Some(block) = &spec.method.basis_adapt
        && block.objective == Some(BasisAdaptObjective::Mp2)
        && !block.shared_with.is_empty()
    {
        return Err(invalid(
            "method.basis_adapt.shared_with",
            "a shared set is adapted to the Hartree-Fock energy; the MP2 objective adapts one \
             molecule",
        ));
    }
    Ok(())
}

/// Run the adaptation a job asks for, and return the job rewritten to run in
/// the adapted set with the report of what the adaptation did. `None` for a
/// job that asks for none.
///
/// # Errors
/// [`QError::InvalidInput`] for malformed controls, an open-shell molecule
/// and the combinations [`refuse_combinations`] names; [`QError::Unsupported`]
/// for a set with nothing to re-contract on this molecule; what the
/// adaptation's SCF calculations raise; [`QError::Cancelled`].
pub(crate) fn prepare(ctx: &Ctx, spec: &JobSpec) -> Result<Option<(JobSpec, BasisAdaptationInfo)>> {
    let Some(options) = options(spec)? else {
        return Ok(None);
    };
    refuse_combinations(spec)?;
    let mol = crate::settings::molecule_of(spec)?;
    let correlated = spec
        .method
        .basis_adapt
        .as_ref()
        .and_then(|block| block.objective)
        == Some(BasisAdaptObjective::Mp2);
    let partners = spec
        .method
        .basis_adapt
        .as_ref()
        .map_or(&[][..], |block| block.shared_with.as_slice());
    let (name, text, info) = if correlated {
        natural(ctx, spec, &mol, options)?
    } else if !partners.is_empty() {
        shared(ctx, spec, mol, partners, &options)?
    } else {
        hartree_fock(ctx, spec, &mol, &options)?
    };
    let mut adapted = spec.clone();
    adapted.method.basis = name;
    adapted.method.basis_definition = Some(text);
    adapted.method.basis_adapt = None;
    Ok(Some((adapted, info)))
}

fn block_reports(blocks: &[BlockReport]) -> Vec<BasisAdaptationBlock> {
    blocks
        .iter()
        .map(|b| BasisAdaptationBlock {
            z: b.z,
            l: b.l,
            primitives: b.primitives,
            functions: b.functions,
            adapted: b.adapted,
        })
        .collect()
}

/// The Hartree–Fock objective: the set's name, its text and the report.
fn hartree_fock(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    options: &Options,
) -> Result<(String, String, BasisAdaptationInfo)> {
    let outcome = basis_adapt::run(ctx, mol, &spec.method.basis, &MdEngine::new(), options)?;
    let energy_primitive = outcome.energy_primitive.ok_or_else(|| QError::Internal {
        location: "qemicore_workflow::basis_adapt".into(),
        message: "the adaptation returned no primitive-basis energy".into(),
    })?;
    let info = BasisAdaptationInfo {
        base: outcome.base,
        name: outcome.name.clone(),
        definition: outcome.text.clone(),
        objective: "closed-shell Hartree-Fock energy".into(),
        functions: outcome.functions,
        primitive_functions: outcome.primitive_functions,
        blocks: block_reports(&outcome.blocks),
        energy_published: outcome.energy_published,
        energy_adapted: outcome.energy_adapted,
        energy_primitive,
        exponents_adapted: options.exponents,
        energy_coefficients: outcome.energy_coefficients,
        exponent_steps: outcome.exponent_steps,
        iterations: outcome.history.len().saturating_sub(1),
        converged: outcome.converged,
        tolerance: options.tolerance,
        scf_runs: outcome.scf_runs,
        correlated: None,
        shared: None,
    };
    Ok((outcome.name, outcome.text, info))
}

/// One set for the job's molecule and its partners: the set's name, its
/// text and the report, whose energies are the job's own molecule's.
fn shared(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: qemicore_mol::Molecule,
    partners: &[qemicore_common::schema::job::MoleculeSpec],
    options: &Options,
) -> Result<(String, String, BasisAdaptationInfo)> {
    let mut molecules = vec![mol];
    for (index, partner) in partners.iter().enumerate() {
        let mut other = spec.clone();
        other.mol = partner.clone();
        molecules.push(crate::settings::molecule_of(&other).map_err(|e| {
            invalid(
                "method.basis_adapt.shared_with",
                format!("molecule {index} cannot be read: {e}"),
            )
        })?);
    }
    let outcome = basis_adapt::run_shared(
        ctx,
        &molecules,
        &spec.method.basis,
        &MdEngine::new(),
        options,
    )?;
    let own = outcome.species[0];
    let energy_primitive = own.energy_primitive.ok_or_else(|| QError::Internal {
        location: "qemicore_workflow::basis_adapt".into(),
        message: "the shared adaptation returned no primitive-basis energy".into(),
    })?;
    let together = outcome.together;
    let info = BasisAdaptationInfo {
        base: together.base,
        name: together.name.clone(),
        definition: together.text.clone(),
        objective: "closed-shell Hartree-Fock energy".into(),
        functions: own.functions,
        primitive_functions: own.primitive_functions,
        blocks: block_reports(&together.blocks),
        energy_published: own.energy_published,
        energy_adapted: own.energy_adapted,
        energy_primitive,
        exponents_adapted: options.exponents,
        energy_coefficients: own.energy_adapted,
        exponent_steps: together.exponent_steps,
        iterations: together.history.len().saturating_sub(1),
        converged: together.converged,
        tolerance: options.tolerance,
        scf_runs: together.scf_runs + 3 * outcome.species.len(),
        correlated: None,
        shared: Some(BasisAdaptationShared {
            separation: basis_adapt::SHARED_SEPARATION,
            energy_published: together.energy_published,
            energy_adapted: together.energy_adapted,
            species: outcome
                .species
                .iter()
                .map(|s| BasisAdaptationSpecies {
                    energy_published: s.energy_published,
                    energy_adapted: s.energy_adapted,
                })
                .collect(),
        }),
    };
    Ok((together.name, together.text, info))
}

/// The MP2 objective: the set's name, its text and the report.
fn natural(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    options: Options,
) -> Result<(String, String, BasisAdaptationInfo)> {
    let tolerance = options.tolerance;
    let outcome = basis_natural::run(
        ctx,
        mol,
        &spec.method.basis,
        &MdEngine::new(),
        &basis_natural::Options {
            hartree_fock: options,
        },
    )?;
    let kept = outcome.kept();
    let info = BasisAdaptationInfo {
        base: outcome.base,
        name: outcome.name.clone(),
        definition: outcome.text.clone(),
        objective: "closed-shell MP2 total energy".into(),
        functions: outcome.functions,
        primitive_functions: outcome.primitive_functions,
        blocks: block_reports(&outcome.blocks),
        energy_published: outcome.published.hartree_fock,
        energy_adapted: kept.hartree_fock,
        energy_primitive: outcome.primitive.hartree_fock,
        exponents_adapted: false,
        energy_coefficients: kept.hartree_fock,
        exponent_steps: 0,
        iterations: outcome.adaptation.history.len().saturating_sub(1),
        converged: outcome.adaptation.converged,
        tolerance,
        scf_runs: outcome.scf_runs,
        correlated: Some(BasisAdaptationCorrelated {
            kept: outcome.chosen.name().into(),
            energy_published: outcome.published.mp2,
            energy_hartree_fock_adapted: outcome.hartree_fock_adapted.mp2,
            energy_natural: outcome.natural.mp2,
            energy_primitive: outcome.primitive.mp2,
        }),
        shared: None,
    };
    Ok((outcome.name, outcome.text, info))
}
