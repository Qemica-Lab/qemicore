//! Restricted valence selection and core folding over the actual bare operator.
//!
//! A closed-shell ECP-RHF/RKS reference takes every selector and carries the
//! outside-MP2 diagnostic. An open-shell ECP-ROHF reference takes the window
//! alone, in its own shared spatial frame: singly occupied orbitals are always
//! active, only doubly occupied ones are folded, the `(alpha, beta)` sector is
//! recorded, and the diagnostic is reported as absent rather than as a number.
//! Which doubly occupied orbitals are folded and which virtuals are kept is
//! the column order inside those classes, and that order is the effective-Fock
//! eigenvalue order of the job's `engine.rohf_convention`.
use super::super::invalid;
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    hash::content_hash,
    schema::{ecp::EcpActiveResource, job::JobSpec, result::ActiveSpaceInfo},
};
use qemicore_corr::{active, ao2mo};
use qemicore_ints::{Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_tensor::dense::Matrix;

pub(super) const CONVENTION: &str = "native-paired-restricted-active-resource/1";
pub(super) const MODEL: &str = "Restricted valence active Hamiltonian with additional doubly occupied valence-core folding, distinct from the removed ECP core. The active-space term is absolute outside-MP2 correlation in a same-sized canonical window, not discarded correlation in a rotated space or a calibrated bound. KS orbital denominators are a heuristic, not a KS energy correction. ECP transferability, basis, omitted-core/spin-orbit, selection, state preparation and complete circuit/physical energy errors remain unestimated; no precision-dominance claim. Ordinary f64 arithmetic, not outward-rounded enclosures.";

pub(super) const OPEN_CONVENTION: &str = "native-paired-rohf-window-active-resource/1";
pub(super) const OPEN_MODEL: &str = "Restricted open-shell valence active Hamiltonian in the shared ECP-ROHF spatial frame, with additional doubly occupied valence-core folding, distinct from the removed ECP core. Class membership (doubly occupied, singly occupied, virtual) is by occupation: every singly occupied orbital is active and only doubly occupied orbitals are folded. Inside the doubly occupied and virtual classes the window takes the reference's columns in effective-Fock eigenvalue order, and those blocks of the effective Fock operator depend on engine.rohf_convention: the encoded matrix elements and norm are those of that convention's orbitals, and a window that splits the doubly occupied or the virtual class can fold and keep different subspaces under the other convention, with a different folded core energy and a different spectrum in the sector; it does so unless the split falls where neither convention mixes orbitals, as between symmetry blocks. A window that takes each of those two classes whole or not at all has the same folded core energy and spectrum under both. The convention is part of the job identity. The recorded active alpha/beta counts are the reference determinant's sector; the encoded operator is spin-free and fixes neither that sector nor total spin. No active-space error term is reported: the outside-MP2 diagnostic is defined for a closed-shell reference only, so the correlation a truncated window leaves outside is unestimated, not zero (a window of every orbital and every electron leaves none outside), and no open-shell second-order, NEVPT2 or enclosed comparison is computed. ECP transferability, basis, omitted-core/spin-orbit, selection, SCF root/stability, state preparation and complete circuit/physical energy errors remain unestimated; no precision-dominance claim. Ordinary f64 arithmetic, not outward-rounded enclosures.";

/// A window over the shared frame of an open-shell ECP-ROHF reference.
pub(super) fn open(spec: &JobSpec) -> bool {
    spec.task.active_space.is_some() && spec.method.method.eq_ignore_ascii_case("ECP-ROHF")
}

/// The one limitation statement for the route a selection takes.
pub(super) fn model(spec: &JobSpec) -> &'static str {
    if open(spec) {
        OPEN_MODEL
    } else {
        super::correction::model(spec)
    }
}

// Everything an open-shell window does not have is refused by name, so no
// closed-shell default is implied. The enclosed comparison and its
// construction are not among the arms below: `resource_active_bound::resolve`
// runs before any route and refuses both for this method in its own words,
// and a diagnostic that reached here regardless is refused by the last arm.
fn validate_open(mult: u32, a: &qemicore_common::schema::job::ActiveSpaceSpec) -> Result<()> {
    if mult <= 1 {
        return Err(invalid(
            "task.active_space",
            "ECP-ROHF window selection requires an open-shell reference (mol.mult > 1); a closed-shell reference is selected through ECP-RHF/RKS, whose selection carries the outside-MP2 diagnostic",
        ));
    }
    if a.selection
        .as_deref()
        .is_some_and(|s| !s.eq_ignore_ascii_case("window"))
    {
        return Err(invalid(
            "task.active_space.selection",
            "an open-shell ECP-ROHF reference supports the window selection only; natural, entropy and AVAS selections use a closed-shell MP2 density or occupied/virtual split and are not implemented for it",
        ));
    }
    match a.diagnostic.as_deref() {
        None => {}
        Some(d) if d.eq_ignore_ascii_case("mp2") => {
            return Err(invalid(
                "task.active_space.diagnostic",
                "the outside-MP2 diagnostic is defined for a closed-shell reference only; omit the diagnostic: an open-shell window reports it as not computed, never as a number",
            ));
        }
        Some(d) if d.eq_ignore_ascii_case("nevpt2") => {
            return Err(invalid(
                "task.active_space.diagnostic",
                "the SC-NEVPT2 diagnostic is not implemented for an open-shell reference",
            ));
        }
        Some(_) => {
            return Err(invalid(
                "task.active_space.diagnostic",
                "an open-shell ECP-ROHF window takes no diagnostic",
            ));
        }
    }
    Ok(())
}

pub(super) fn canonical(spec: &mut JobSpec) -> Result<()> {
    let Some(a) = spec.task.active_space.as_ref() else {
        return Ok(());
    };
    let open = open(spec);
    if open {
        validate_open(spec.mol.mult, a)?;
    } else if ["ECP-UHF", "ECP-UKS"].contains(&spec.method.method.as_str()) {
        return Err(invalid(
            "task.active_space",
            "paired active selection requires one shared spatial frame: closed-shell ECP-RHF/RKS, or open-shell ECP-ROHF with the window selection; an unrestricted reference has two spin frames and no single doubly occupied core to fold",
        ));
    } else if !["ECP-RHF", "ECP-RKS"].contains(&spec.method.method.as_str()) || spec.mol.mult != 1 {
        return Err(invalid(
            "task.active_space",
            "paired active selection requires closed-shell ECP-RHF/RKS, or open-shell ECP-ROHF with the window selection",
        ));
    }
    if a.atomic_orbitals
        .as_ref()
        .is_some_and(|v| v.len() > 64 || v.iter().any(|s| s.len() > 64))
    {
        return Err(invalid(
            "task.active_space",
            "at most 64 atomic labels of 64 bytes each",
        ));
    }
    let original = spec.clone();
    crate::settings::canonicalize_active_space(&original, spec)?;
    let a = spec
        .task
        .active_space
        .as_ref()
        .expect("resolved active space");
    if open {
        // Every singly occupied orbital is active, and the rest are pairs.
        let single = spec.mol.mult - 1;
        if a.electrons < single
            || !(a.electrons - single).is_multiple_of(2)
            || a.electrons > 64
            || !(2..=32).contains(&a.orbitals)
        {
            return Err(invalid(
                "task.active_space",
                "an open-shell window requires the mol.mult - 1 unpaired electrons plus whole pairs, at most 64 valence electrons and 2..=32 active orbitals",
            ));
        }
    } else if matches!(a.selection.as_deref(), Some("window" | "natural"))
        && (!a.electrons.is_multiple_of(2) || a.electrons > 64 || !(2..=32).contains(&a.orbitals))
    {
        return Err(invalid(
            "task.active_space",
            "require even valence electrons <=64 and 2..=32 active orbitals",
        ));
    }
    Ok(())
}

pub(super) fn validate(spec: &JobSpec, pair: &PairedBasis) -> Result<()> {
    let Some(settings) = crate::settings::resolve_active_space(spec)? else {
        return Ok(());
    };
    let n = pair.basis().n_functions();
    if open(spec) {
        validate_space(&open_window(pair.occupation(), n, &settings)?.space)?;
        return Ok(());
    }
    let occupied = pair.occupation().alpha;
    if occupied == 0 || occupied >= n {
        return Err(invalid(
            "task.active_space",
            "selection diagnostics require occupied and virtual valence orbitals",
        ));
    }
    if ["window", "natural"].contains(&settings.selection) {
        let space = active::window(occupied, n, settings.electrons, settings.orbitals)?;
        validate_space(&space)?;
    }
    Ok(())
}

// The reference's columns are doubly occupied, then singly occupied, then
// virtual: occupation is by column, so the classes are index ranges.
fn open_window(
    occupation: qemicore_mol::Occupation,
    n: usize,
    settings: &crate::settings::ActiveSpaceSettings,
) -> Result<active::OpenWindow> {
    let single = occupation
        .alpha
        .checked_sub(occupation.beta)
        .filter(|single| *single > 0)
        .ok_or_else(|| {
            invalid(
                "task.active_space",
                "an open-shell window requires more alpha than beta valence electrons",
            )
        })?;
    active::window_open(
        occupation.beta,
        single,
        n,
        settings.electrons,
        settings.orbitals,
    )
}

fn validate_space(space: &active::ActiveSpace) -> Result<()> {
    if space.orbitals() < 2 || space.electrons == 0 {
        return Err(invalid(
            "task.active_space",
            "SF/DF resources require at least two active orbitals and nonzero active electrons",
        ));
    }
    Ok(())
}

pub(super) struct Target {
    pub one: Matrix<f64>,
    pub two: Vec<f64>,
    pub info: ActiveSpaceInfo,
    pub binding: EcpActiveResource,
    /// The identity the target operator and its frame are hashed under.
    pub convention: &'static str,
}

impl Target {
    /// The active-space part of this target's budget: the diagnostic's term,
    /// or for an open-shell window the omission it recorded. An absent
    /// diagnostic never becomes a zero term, a term is never dropped
    /// silently, and a reason this build does not name is not composed.
    pub(super) fn composition(&self) -> Result<qemicore_resource::budget::ActiveSpaceComposition> {
        use qemicore_resource::budget::{ActiveSpaceComposition, recorded_open_shell_omission};
        let Some(recorded) = self.info.correlation_outside_omitted.as_deref() else {
            return Ok(ActiveSpaceComposition::Term(Box::new(
                crate::resource_active_correction::term(&self.info)?,
            )));
        };
        if self.info.correlation_outside.is_some()
            || self.info.bound.is_some()
            || self.info.correction.is_some()
        {
            return Err(invalid(
                "task.active_space",
                "an omitted active-space diagnostic was recorded beside a computed one",
            ));
        }
        recorded_open_shell_omission(recorded)
            .map(ActiveSpaceComposition::Omitted)
            .ok_or_else(|| {
                invalid(
                    "task.active_space",
                    "the recorded active-space omission is not one an open-shell window names",
                )
            })
    }
}

pub(super) fn bind(
    raw: &mut qemicore_common::schema::ecp::EcpResource,
    target: &Target,
    ion: f64,
) -> Result<()> {
    raw.operator_hash = content_hash(
        &(
            target.one.as_slice(),
            &target.two,
            ion,
            target.info.core_energy,
            target.binding.occupation,
        ),
        target.convention,
    )?
    .to_string();
    raw.active = Some(target.binding.clone());
    Ok(())
}

pub(super) fn prepare(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    h: &ao2mo::ecp::Hamiltonian,
    model: &qemicore_ints::relativistic::ecp::LocalTerms,
    coefficients: &Matrix<f64>,
    energies: &[f64],
) -> Result<Option<Target>> {
    let Some(settings) = crate::settings::resolve_active_space(spec)? else {
        return Ok(None);
    };
    if open(spec) {
        return prepare_open(ctx, h, coefficients, &settings).map(Some);
    }
    let stage = ctx.stage("ecp/resource/active");
    ctx.check_cancelled()?;
    let n = coefficients.cols();
    let occupied = h.occupation().alpha;
    let choice = select(ctx, pair, h, coefficients, energies, &settings)?;
    validate_space(&choice.space)?;
    let window = active::window(occupied, n, choice.space.electrons, choice.space.orbitals())?;
    let outside = active::correlation_outside(
        ctx,
        h.two_body(),
        &Matrix::identity(n),
        energies,
        occupied,
        &window,
    )?;
    let selected = coefficients.matmul(&choice.rotation)?;
    // The source assembler checked C^T S C; a full Euclidean orthogonal
    // rotation preserves it. Validate the actual used rotation, not its intent.
    validate_rotation(&choice.rotation)?;
    let (projected, bound, ao_source_hash) = if settings.enclosed {
        let e = super::enclosed::prepare(ctx, pair, model, &selected, &choice.space)?;
        (e.operator, Some(e.info), Some(e.source_hash))
    } else {
        (
            active::hamiltonian(
                ctx,
                h.one_body(),
                h.two_body(),
                &choice.rotation,
                &choice.space,
            )?,
            None,
            None,
        )
    };
    validate_target(&projected, Some(outside))?;
    let correction = super::correction::run(ctx, spec, h, &choice.rotation, &choice.space)?;
    let mut binding = binding(h, &selected, &choice.space, projected.core_energy)?;
    binding.ao_source_hash = ao_source_hash;
    binding.model = super::correction::model(spec).into();
    let info = ActiveSpaceInfo {
        bound,
        correction,
        electrons: choice.space.electrons,
        spin_electrons: None,
        orbitals: choice.space.orbitals(),
        core_orbitals: choice.space.core.len(),
        selection: settings.selection.into(),
        core_energy: projected.core_energy,
        occupations: choice.occupations,
        correlation_outside: Some(outside),
        correlation_outside_omitted: None,
        atomic_orbitals: settings.avas.as_ref().map(|a| a.labels.clone()),
        threshold: settings
            .avas
            .as_ref()
            .map(|a| a.threshold)
            .or(settings.entropy),
        projections: choice.projections,
        entropies: choice.entropies,
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Some(Target {
        one: projected.one_body,
        two: projected.two_body,
        info,
        binding,
        convention: CONVENTION,
    }))
}

// The open-shell window in the reference's own frame. No rotation and no MP2
// density enter, and no orbital energy is read: the class of a column is its
// occupation, and the folded core is doubly occupied by construction, so the
// closed-shell core contraction is the exact one. The order of the columns
// inside the doubly occupied and virtual classes is the reference's, which is
// the eigenvalue order of its effective Fock operator and so follows
// `engine.rohf_convention`: a window that splits either class can be a
// different subspace under the other convention, and is one unless the split
// falls where neither convention mixes orbitals. The frame is hashed into
// the binding and the convention into the job, so the two are never confused.
fn prepare_open(
    ctx: &Ctx,
    h: &ao2mo::ecp::Hamiltonian,
    coefficients: &Matrix<f64>,
    settings: &crate::settings::ActiveSpaceSettings,
) -> Result<Target> {
    let stage = ctx.stage("ecp/resource/active");
    ctx.check_cancelled()?;
    let n = coefficients.cols();
    let window = open_window(h.occupation(), n, settings)?;
    validate_space(&window.space)?;
    let projected = active::hamiltonian(
        ctx,
        h.one_body(),
        h.two_body(),
        &Matrix::identity(n),
        &window.space,
    )?;
    validate_target(&projected, None)?;
    let mut binding = binding(h, coefficients, &window.space, projected.core_energy)?;
    binding.selected_frame_hash = content_hash(
        &(
            coefficients.rows(),
            coefficients.cols(),
            coefficients.as_slice(),
        ),
        OPEN_CONVENTION,
    )?
    .to_string();
    binding.occupation = [window.alpha, window.beta];
    binding.model = OPEN_MODEL.into();
    let info = ActiveSpaceInfo {
        bound: None,
        correction: None,
        electrons: window.space.electrons,
        spin_electrons: Some([window.alpha, window.beta]),
        orbitals: window.space.orbitals(),
        core_orbitals: window.space.core.len(),
        selection: settings.selection.into(),
        core_energy: projected.core_energy,
        occupations: None,
        correlation_outside: None,
        // Nothing folded and no orbital left out: nothing is truncated, and
        // the reason says that instead of "unknown". Still no number.
        correlation_outside_omitted: Some(
            qemicore_resource::budget::open_shell_omission(
                window.space.core.is_empty() && window.space.orbitals() == n,
            )
            .into(),
        ),
        atomic_orbitals: None,
        threshold: None,
        projections: None,
        entropies: None,
    };
    drop(stage);
    ctx.check_cancelled()?;
    Ok(Target {
        one: projected.one_body,
        two: projected.two_body,
        info,
        binding,
        convention: OPEN_CONVENTION,
    })
}

struct Choice {
    rotation: Matrix<f64>,
    space: active::ActiveSpace,
    occupations: Option<Vec<f64>>,
    projections: Option<Vec<f64>>,
    entropies: Option<Vec<f64>>,
}

fn validate_target(projected: &active::ActiveHamiltonian, outside: Option<f64>) -> Result<()> {
    if outside.is_some_and(|v| !v.is_finite())
        || !projected.core_energy.is_finite()
        || projected
            .one_body
            .as_slice()
            .iter()
            .chain(&projected.two_body)
            .any(|x| !x.is_finite())
    {
        return Err(invalid(
            "task.active_space",
            "nonfinite selected operator or diagnostic",
        ));
    }
    Ok(())
}

fn binding(
    h: &ao2mo::ecp::Hamiltonian,
    selected: &Matrix<f64>,
    space: &active::ActiveSpace,
    core_energy: f64,
) -> Result<EcpActiveResource> {
    Ok(EcpActiveResource {
        ao_source_hash: None,
        source_operator_hash: content_hash(
            &(
                h.one_body().as_slice(),
                h.two_body(),
                h.ion_repulsion(),
                h.occupation().alpha,
                h.occupation().beta,
            ),
            super::CONVENTION,
        )?
        .to_string(),
        selected_frame_hash: content_hash(
            &(selected.rows(), selected.cols(), selected.as_slice()),
            CONVENTION,
        )?
        .to_string(),
        core: space.core.clone(),
        selected: space.active.clone(),
        occupation: [space.electrons / 2; 2],
        core_energy,
        model: MODEL.into(),
    })
}

fn validate_rotation(rotation: &Matrix<f64>) -> Result<()> {
    let metric = rotation.transpose().matmul(rotation)?;
    for p in 0..metric.rows() {
        for q in 0..metric.cols() {
            let residual = (metric.get(p, q) - if p == q { 1. } else { 0. }).abs();
            if !residual.is_finite() || residual > 1e-8 {
                return Err(invalid(
                    "task.active_space",
                    "selected full-frame rotation is not orthogonal",
                ));
            }
        }
    }
    Ok(())
}

fn select(
    ctx: &Ctx,
    pair: &PairedBasis,
    h: &ao2mo::ecp::Hamiltonian,
    coefficients: &Matrix<f64>,
    energies: &[f64],
    settings: &crate::settings::ActiveSpaceSettings,
) -> Result<Choice> {
    let n = coefficients.cols();
    let occupied = h.occupation().alpha;
    let identity = Matrix::identity(n);
    let mut occupations = None;
    let mut projections = None;
    let mut entropies = None;
    let (rotation, space) = match settings.selection {
        "avas" => {
            let a = settings.avas.as_ref().expect("resolved AVAS");
            let overlap = MdEngine.one_electron(
                ctx,
                pair.molecule(),
                pair.basis(),
                OneElectronOperator::Overlap,
                Derivative::Value,
            )?;
            let selected = active::avas(
                ctx,
                &overlap,
                coefficients,
                occupied,
                &a.functions,
                a.threshold,
            )?;
            let rotation = coefficients
                .transpose()
                .matmul(&overlap)?
                .matmul(&selected.coefficients)?;
            projections = Some(selected.projections);
            (rotation, selected.space)
        }
        "natural" | "entropy" => {
            let natural =
                active::natural_orbitals(ctx, h.two_body(), &identity, energies, occupied)?;
            let space = if settings.selection == "natural" {
                active::by_occupation(&natural, settings.electrons, settings.orbitals)?
            } else {
                let (space, values) =
                    active::by_entropy(&natural, settings.entropy.expect("resolved entropy"))?;
                entropies = Some(values);
                space
            };
            occupations = Some(
                space
                    .active
                    .iter()
                    .map(|&i| natural.occupations[i])
                    .collect(),
            );
            (natural.coefficients, space)
        }
        _ => (
            identity,
            active::window(occupied, n, settings.electrons, settings.orbitals)?,
        ),
    };
    Ok(Choice {
        rotation,
        space,
        occupations,
        projections,
        entropies,
    })
}
