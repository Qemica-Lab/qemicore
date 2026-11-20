//! Fragment → active space → quantum region.
//!
//! The quantum stack consumes one thing: a second-quantised Hamiltonian over
//! a few orthonormal orbitals, a particle sector, and the constant to add to
//! its ground-state energy (`qemicore_corr::active::ActiveHamiltonian` and
//! what surrounds it in the resource path). This module manufactures that
//! object from a choice of atoms, by either embedding, and says what the
//! choice cost.
//!
//! # The region
//!
//! * [`Embedding::Dmet`] — the fragment's atoms and their Schmidt bath
//!   ([`crate::dmet`]): the cluster's interacting-bath Hamiltonian, with the
//!   core determinant's energy as the Hamiltonian's `core_energy` and the
//!   nuclear repulsion as the classical term. A wavefunction of this region
//!   times the core determinant is a wavefunction of the molecule, so the
//!   region's energy is a variational energy of the whole molecule — not the
//!   democratically partitioned DMET energy, which needs a partition and a
//!   density; this one needs neither and is what a single quantum region
//!   returns.
//! * [`Embedding::Projection`] — the subsystem's embedded orbitals
//!   ([`crate::projection`]), the environment's level-shifted ones removed
//!   (their amplitudes are of order one over the shift), over the embedded
//!   operator `h + v_emb + μ P_B`. The classical term is the nuclear
//!   repulsion plus `E_low[γ_A + γ_B] − E_low[γ_A] − tr[γ_A v_emb]`.
//!
//! Either region may be cut further to a [`Window`] of electrons and
//! orbitals around the region's own Fermi level, in the region's canonical
//! Hartree–Fock orbitals, with the orbitals below the window folded into the
//! one-body term and `core_energy`. The cut is reported with the MP2
//! correlation energy it leaves outside — a heuristic `ε_active-space`, not
//! part of the embedding error.
//!
//! In every case
//!
//! ```text
//! E = E₀(hamiltonian) + hamiltonian.core_energy + classical_energy
//! ```
//!
//! with `E₀` the ground-state energy of the one- and two-body terms in the
//! stated sector.
//!
//! # Systematic
//!
//! The input is a sequence of nested atom sets, each containing the last.
//! Every step's region is built and its energy measured with one classical
//! solver, and the change from the step before is reported.
//!
//! # `ε_embedding`, and what it rests on
//!
//! * When the last step is the whole molecule the embedding is the identity
//!   and the term is zero, as a bound.
//! * Otherwise, with at least two steps and an environment described by
//!   Hartree–Fock — a DMET region, or projection embedding in a
//!   Hartree–Fock low level — it is the magnitude of the energy change
//!   between the last two steps: the correlation energy the larger region
//!   gained. A measured difference, labelled a heuristic, and not a bound: a
//!   sequence can plateau before it converges.
//! * For projection embedding in a density functional no term is returned
//!   from total energies. Moving atoms from the environment to the subsystem
//!   replaces the functional's energy for them by the wavefunction method's,
//!   and the two differ by far more than any boundary effect (measured for
//!   methanol in the tests: 0.13 Eh for one carbon atom). The embedding error
//!   of that method belongs to an energy *difference* between two molecules
//!   or geometries, which one pipeline run does not have.
//! * With one step that is not the whole molecule, or with the mean-field
//!   solver (whose energy is the reference's for every region and so
//!   measures nothing), no term is returned, with the reason. Nothing here
//!   invents a bound.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_corr::active::{self, ActiveHamiltonian, ActiveSpace};
use qemicore_corr::cc::{self, CcsdSettings};
use qemicore_scf::fock::FockContribution;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use crate::Reference;
use crate::linear::{self, mebibytes};
use crate::projection::{self, HighLevel, ProjectionSettings};
use crate::scf::{self, MeanField, ScfSettings};
use crate::solve::{self, Solver};
use crate::{dmet, fragment};

/// Fraction of the level shift that separates the environment's shifted
/// orbitals from the subsystem's in a projection-embedded region: an
/// embedded orbital energy at or above this fraction of the shift is an
/// environment orbital and is left out of the region.
pub const SHIFTED_ORBITAL_CUT: f64 = 0.5;

/// Which embedding makes the region.
#[derive(Clone, Copy)]
pub enum Embedding<'a> {
    /// Fragment plus Schmidt bath, interacting-bath Hamiltonian.
    Dmet {
        /// Singular values at or below this get no bath orbital; see
        /// [`crate::dmet::DmetSettings::bath_threshold`].
        bath_threshold: f64,
    },
    /// The subsystem's orbitals in the projection-embedding potential of the
    /// rest.
    Projection {
        /// The low level the reference was converged with: its
        /// exchange-correlation term, or `None` for Hartree–Fock.
        low_level: Option<&'a dyn FockContribution>,
        /// The level shift, in Hartree.
        level_shift: f64,
    },
}

impl std::fmt::Debug for Embedding<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dmet { bath_threshold } => f
                .debug_struct("Dmet")
                .field("bath_threshold", bath_threshold)
                .finish(),
            Self::Projection {
                low_level,
                level_shift,
            } => f
                .debug_struct("Projection")
                .field("low_level", &low_level.map(FockContribution::name))
                .field("level_shift", level_shift)
                .finish(),
        }
    }
}

/// A further cut of a region to the orbitals nearest its Fermi level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Active electrons; even.
    pub electrons: usize,
    /// Active orbitals.
    pub orbitals: usize,
}

/// Settings for a fragment-to-quantum-region pipeline.
#[derive(Debug, Clone, Copy)]
pub struct PipelineSettings<'a> {
    /// The embedding.
    pub embedding: Embedding<'a>,
    /// An optional window inside each region. A region smaller than the
    /// window is refused, not padded.
    pub window: Option<Window>,
    /// The classical solver each region's energy is measured with.
    pub solver: Solver,
    /// Convergence of the regions' self-consistent fields.
    pub scf: ScfSettings,
    /// Coupled-cluster convergence; its frozen core must be `None` — a
    /// [`Window`] is how orbitals are frozen here.
    pub ccsd: CcsdSettings,
}

/// What a [`Window`] removed from a region.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowReport {
    /// Occupied region orbitals frozen below the window.
    pub frozen_occupied: usize,
    /// Virtual region orbitals discarded above it.
    pub discarded_virtuals: usize,
    /// MP2 correlation energy of the region that the window leaves outside.
    pub mp2_outside: f64,
    /// That number as an `ε_active-space` term: a heuristic, not a bound.
    pub error: ErrorTerm,
}

/// A Hamiltonian the quantum stack can be handed.
#[derive(Debug, Clone)]
pub struct QuantumRegion {
    /// One- and two-body terms over the region's orbitals, and the
    /// electronic energy of everything frozen outside them.
    pub hamiltonian: ActiveHamiltonian,
    /// Atomic-orbital coefficients of the region's orbitals, `nbf × m`.
    pub orbitals: Matrix<f64>,
    /// α electrons in the region.
    pub alpha: usize,
    /// β electrons in the region.
    pub beta: usize,
    /// Doubly occupied orbitals frozen outside the region and folded into
    /// the Hamiltonian: the DMET core determinant and anything below a
    /// window. The projection environment is not counted — it enters through
    /// the potential, not as frozen orbitals of this Hamiltonian.
    pub frozen_orbitals: usize,
    /// The classical energy to add to the region's ground-state energy and
    /// `hamiltonian.core_energy`: nuclear repulsion and, for projection
    /// embedding, the low-level environment terms.
    pub classical_energy: f64,
    /// Total energy of the region's Hartree–Fock determinant, classical
    /// terms included.
    pub mean_field_energy: f64,
    /// What a window removed, when one was applied.
    pub window: Option<WindowReport>,
}

/// One step of an enlargement sequence.
#[derive(Debug, Clone)]
pub struct Step {
    /// The atoms of the fragment or subsystem, ascending.
    pub atoms: Vec<usize>,
    /// The region those atoms give.
    pub region: QuantumRegion,
    /// Total energy of the region with the pipeline's solver.
    pub energy: f64,
    /// `energy` minus the previous step's; `None` for the first.
    pub change: Option<f64>,
}

/// What a pipeline produced.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    /// One entry per atom set, in order.
    pub steps: Vec<Step>,
    /// `ε_embedding` for the last step's region, when there is a basis for
    /// one.
    pub embedding_error: Option<ErrorTerm>,
    /// What that term rests on, or why there is none.
    pub embedding_error_basis: String,
    /// The solver the energies were measured with.
    pub solver: Solver,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

fn numeric(message: String) -> QError {
    QError::Numeric {
        operation: "embed/pipeline".into(),
        message,
    }
}

/// An embedded problem before any window: an orthonormal-basis Hamiltonian,
/// its determinant, and the constants around it.
struct Problem {
    one_body: Matrix<f64>,
    two_body: Vec<f64>,
    pairs: usize,
    core_energy: f64,
    orbitals: Matrix<f64>,
    classical: f64,
    frozen: usize,
    guess: Matrix<f64>,
}

/// The atom sets, each sorted, validated as a strictly growing nest.
fn nested(sequence: &[Vec<usize>], atoms: usize) -> Result<Vec<Vec<usize>>> {
    if sequence.is_empty() {
        return Err(invalid(
            "embed.pipeline.sequence",
            "no atom set was given".into(),
        ));
    }
    let mut out: Vec<Vec<usize>> = Vec::with_capacity(sequence.len());
    for (index, set) in sequence.iter().enumerate() {
        let (mut sorted, _) = fragment::validate_atoms(std::slice::from_ref(set), atoms).map_err(
            |error| match error {
                QError::InvalidInput { message, .. } => invalid(
                    "embed.pipeline.sequence",
                    format!("step {index}: {message}"),
                ),
                other => other,
            },
        )?;
        let sorted = sorted.remove(0);
        if let Some(previous) = out.last()
            && !(previous.len() < sorted.len() && previous.iter().all(|a| sorted.contains(a)))
        {
            return Err(invalid(
                "embed.pipeline.sequence",
                format!(
                    "step {index} does not enlarge step {}: an enlargement sequence is \
                     nested, each atom set strictly containing the last",
                    index - 1
                ),
            ));
        }
        out.push(sorted);
    }
    Ok(out)
}

/// The DMET cluster of one atom set as a problem.
fn dmet_problem(
    ctx: &Ctx,
    reference: &Reference<'_>,
    ao_density: &Matrix<f64>,
    atoms: &[usize],
    bath_threshold: f64,
) -> Result<Problem> {
    let fragmentation = fragment::run(ctx, reference, std::slice::from_ref(&atoms.to_vec()))?;
    let cluster = dmet::cluster(
        ctx,
        reference,
        ao_density,
        &fragmentation,
        0,
        bath_threshold,
    )?;
    Ok(Problem {
        one_body: cluster.h_embed,
        two_body: cluster.eri,
        pairs: cluster.pairs,
        core_energy: cluster.core_energy,
        orbitals: cluster.coefficients,
        classical: reference.nuclear_repulsion,
        frozen: cluster.core_pairs,
        guess: cluster.density,
    })
}

/// The projection-embedded subsystem of one atom set as a problem.
fn projection_problem(
    ctx: &Ctx,
    reference: &Reference<'_>,
    low_level: Option<&dyn FockContribution>,
    level_shift: f64,
    atoms: &[usize],
    settings: &PipelineSettings<'_>,
) -> Result<Problem> {
    let embedded = projection::embed(
        ctx,
        reference,
        low_level,
        atoms,
        &ProjectionSettings {
            high_level: HighLevel::Wavefunction(Solver::MeanField),
            level_shift,
            scf: settings.scf,
            ccsd: settings.ccsd,
        },
    )?;
    let nmo = embedded.coefficients.cols();
    let kept = nmo - embedded.environment;
    let energies = &embedded.orbital_energies;
    let cut = SHIFTED_ORBITAL_CUT * level_shift;
    if energies[..kept].iter().any(|e| *e >= cut) || energies[kept..].iter().any(|e| *e < cut) {
        return Err(numeric(format!(
            "the embedded orbitals do not separate into {kept} below and {} above half the \
             level shift: the environment's orbitals cannot be told from the subsystem's",
            embedded.environment
        )));
    }
    let orbitals = linear::columns(&embedded.coefficients, 0..kept)?;
    let space = ActiveSpace {
        core: Vec::new(),
        active: (0..kept).collect(),
        electrons: 2 * embedded.subsystem,
    };
    let h = active::hamiltonian(ctx, &embedded.one_body, reference.eri, &orbitals, &space)?;
    let mut guess = Matrix::zeros(kept, kept);
    for k in 0..embedded.subsystem {
        guess.set(k, k, 1.0);
    }
    Ok(Problem {
        one_body: linear::symmetrized(&h.one_body),
        two_body: h.two_body,
        pairs: embedded.subsystem,
        core_energy: 0.0,
        orbitals,
        classical: reference.nuclear_repulsion + embedded.add_back(),
        frozen: 0,
        guess,
    })
}

/// Hartree–Fock of an orthonormal-basis problem.
fn mean_field(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    two_body: &[f64],
    pairs: usize,
    guess: &Matrix<f64>,
    settings: ScfSettings,
) -> Result<MeanField> {
    scf::solve(
        ctx,
        "embed/pipeline/region-scf",
        one_body,
        pairs,
        Some(guess),
        settings,
        &mut |density| scf::hartree_fock_term(ctx, two_body, density),
    )
}

/// A region's Hamiltonian with its determinant, before it is measured.
struct Cut {
    hamiltonian: ActiveHamiltonian,
    orbitals: Matrix<f64>,
    pairs: usize,
    frozen: usize,
    report: Option<WindowReport>,
    determinant: MeanField,
}

/// Cut `problem`, whose Hartree–Fock solution is `whole`, to `window`.
fn windowed(
    ctx: &Ctx,
    problem: &Problem,
    whole: &MeanField,
    window: Window,
    settings: ScfSettings,
) -> Result<Cut> {
    let n = problem.one_body.rows();
    let space =
        active::window(problem.pairs, n, window.electrons, window.orbitals).map_err(|error| {
            match error {
                QError::InvalidInput { message, .. } => invalid(
                    "embed.pipeline.window",
                    format!(
                        "{message} (the region has {} electrons in {n} orbitals)",
                        2 * problem.pairs
                    ),
                ),
                other => other,
            }
        })?;
    let cut = active::hamiltonian(
        ctx,
        &problem.one_body,
        &problem.two_body,
        &whole.coefficients,
        &space,
    )?;
    let pairs = window.electrons / 2;
    let mp2_outside = if problem.pairs == 0 || problem.pairs == n {
        0.0
    } else {
        active::correlation_outside(
            ctx,
            &problem.two_body,
            &whole.coefficients,
            &whole.orbital_energies,
            problem.pairs,
            &space,
        )?
    };
    let mut error = ErrorTerm::symmetric(
        TermKind::ActiveSpace,
        mp2_outside,
        ConfidenceBasis::Heuristic,
    );
    error.source = Some(
        "MP2 correlation energy of the embedded region outside the window; not a bound".into(),
    );
    let active_orbitals = linear::columns(&whole.coefficients, space.active.iter().copied())?;
    let one_body = linear::symmetrized(&cut.one_body);
    let mut guess = Matrix::zeros(window.orbitals, window.orbitals);
    for k in 0..pairs {
        guess.set(k, k, 1.0);
    }
    let determinant = mean_field(ctx, &one_body, &cut.two_body, pairs, &guess, settings)?;
    Ok(Cut {
        hamiltonian: ActiveHamiltonian {
            one_body,
            two_body: cut.two_body,
            core_energy: problem.core_energy + cut.core_energy,
        },
        orbitals: problem.orbitals.matmul(&active_orbitals)?,
        pairs,
        frozen: problem.frozen + space.core.len(),
        report: Some(WindowReport {
            frozen_occupied: space.core.len(),
            discarded_virtuals: n - space.core.len() - space.active.len(),
            mp2_outside,
            error,
        }),
        determinant,
    })
}

/// The correlation energy of the pipeline's solver on a region.
fn correlation(ctx: &Ctx, cut: &Cut, settings: &PipelineSettings<'_>) -> Result<f64> {
    let m = cut.hamiltonian.one_body.rows();
    if settings.solver == Solver::MeanField || cut.pairs == 0 || cut.pairs == m {
        return Ok(0.0);
    }
    let overlap = solve::unit_overlap(m);
    let embedded = cc::Reference {
        core_hamiltonian: &cut.hamiltonian.one_body,
        overlap: &overlap,
        eri: &cut.hamiltonian.two_body,
        coefficients: &cut.determinant.coefficients,
        alpha: cut.pairs,
        beta: cut.pairs,
    };
    Ok(solve::correlation(
        ctx,
        &embedded,
        &cut.determinant.orbital_energies,
        cut.determinant.energy,
        settings.solver,
        settings.ccsd,
    )?
    .correlation)
}

/// Cut a problem to a window, measure it, and assemble the step's region.
fn region(
    ctx: &Ctx,
    problem: Problem,
    settings: &PipelineSettings<'_>,
) -> Result<(QuantumRegion, f64)> {
    let whole = mean_field(
        ctx,
        &problem.one_body,
        &problem.two_body,
        problem.pairs,
        &problem.guess,
        settings.scf,
    )?;
    let classical = problem.classical;
    let cut = match settings.window {
        Some(window) => windowed(ctx, &problem, &whole, window, settings.scf)?,
        None => Cut {
            hamiltonian: ActiveHamiltonian {
                one_body: problem.one_body,
                two_body: problem.two_body,
                core_energy: problem.core_energy,
            },
            orbitals: problem.orbitals,
            pairs: problem.pairs,
            frozen: problem.frozen,
            report: None,
            determinant: whole,
        },
    };
    let correlation = correlation(ctx, &cut, settings)?;
    let mean_field_energy = cut.determinant.energy + cut.hamiltonian.core_energy + classical;
    let energy = mean_field_energy + correlation;
    if !energy.is_finite() {
        return Err(numeric("the region's energy is not finite".into()));
    }
    Ok((
        QuantumRegion {
            hamiltonian: cut.hamiltonian,
            orbitals: cut.orbitals,
            alpha: cut.pairs,
            beta: cut.pairs,
            frozen_orbitals: cut.frozen,
            classical_energy: classical,
            mean_field_energy,
            window: cut.report,
        },
        energy,
    ))
}

/// The `ε_embedding` term for the last step's region and what it rests on,
/// or no term and the reason there is none.
fn embedding_term(
    steps: &[Step],
    atoms: usize,
    settings: &PipelineSettings<'_>,
) -> (Option<ErrorTerm>, String) {
    let last = &steps[steps.len() - 1];
    let (term, basis) = if last.atoms.len() == atoms {
        (
            Some(ErrorTerm::symmetric(
                TermKind::Embedding,
                0.0,
                ConfidenceBasis::Bound,
            )),
            "the last region is the whole molecule: the embedding is the identity".to_owned(),
        )
    } else if matches!(
        settings.embedding,
        Embedding::Projection {
            low_level: Some(_),
            ..
        }
    ) {
        (
            None,
            "total energies of two subsystem sizes in a density-functional environment differ \
             by the functional's own error on the atoms that changed sides, not by a boundary \
             effect; this embedding's error is defined for an energy difference"
                .to_owned(),
        )
    } else if settings.solver == Solver::MeanField {
        (
            None,
            "with the mean-field solver every region in a Hartree-Fock environment has the \
             reference's own energy, so a change between sizes measures no boundary effect; \
             measure with a correlated solver"
                .to_owned(),
        )
    } else if let Some(change) = last.change {
        let previous = &steps[steps.len() - 2];
        (
            Some(ErrorTerm::symmetric(
                TermKind::Embedding,
                change.abs(),
                ConfidenceBasis::Heuristic,
            )),
            format!(
                "energy change between the last two fragment sizes ({} and {} atoms) with the \
                 {} solver; a measured difference, not a bound",
                previous.atoms.len(),
                last.atoms.len(),
                settings.solver.name()
            ),
        )
    } else {
        (
            None,
            "one fragment size that is not the whole molecule measures nothing about its own \
             boundary; give an enlargement sequence"
                .to_owned(),
        )
    };
    let term = term.map(|mut term| {
        term.source = Some(basis.clone());
        term
    });
    (term, basis)
}

/// Storage one step is admitted for while it is built, in bytes: sixty
/// `nbf × nbf` matrices and three `nbf⁴` arrays (the region's integrals, a
/// transformation intermediate and a windowed copy), rounded up to a
/// mebibyte. An upper bound: a region is rarely the whole basis. The regions
/// returned are the caller's and are not held against the budget.
///
/// # Errors
/// [`QError::InvalidInput`] if the count overflows.
pub fn workspace_bytes(nbf: usize) -> Result<u64> {
    let count = || -> Option<u128> {
        let square = linear::squares(1, nbf)?;
        square
            .checked_mul(square)?
            .checked_mul(3)?
            .checked_add(square.checked_mul(60)?)
    };
    mebibytes(count())
}

/// Build the quantum region of every atom set in `sequence`, measure each
/// with the settings' solver, and estimate the embedding error of the last.
///
/// # Errors
/// [`QError::Unsupported`] for an open-shell reference and for whatever the
/// embedding or the solver refuses (a region above the solver's ceiling, a
/// subsystem boundary through an orbital); [`QError::InvalidInput`] for an
/// inconsistent reference, a sequence that is empty or not strictly nested,
/// atom sets that are empty or name atoms the molecule does not have, a
/// window that does not fit a region, a frozen core in the coupled-cluster
/// settings, and settings out of range; [`QError::Numeric`] for a basis too
/// close to linear dependence, a cluster that is not a determinant, and
/// solver failures; [`QError::ScfNoConvergence`]; [`QError::MemoryExceeded`]
/// and [`QError::Cancelled`].
pub fn run(
    ctx: &Ctx,
    reference: &Reference<'_>,
    sequence: &[Vec<usize>],
    settings: PipelineSettings<'_>,
) -> Result<PipelineResult> {
    let ctx = ctx.child("embed/pipeline");
    ctx.check_cancelled()?;
    let shape = reference.validate("the embedding pipeline")?;
    let sets = nested(sequence, reference.atoms)?;
    settings.scf.validate()?;
    if settings.ccsd.frozen_core.is_some_and(|frozen| frozen > 0) {
        return Err(invalid(
            "embed.pipeline.ccsd.frozen_core",
            "orbitals are frozen here by a window, not by a frozen-core count".into(),
        ));
    }
    if let Embedding::Dmet { bath_threshold } = settings.embedding {
        dmet::check_bath_threshold(bath_threshold)?;
    }
    let bytes = workspace_bytes(shape.nbf)?;
    let ao_density = reference.density(shape.occupied);

    let mut steps: Vec<Step> = Vec::with_capacity(sets.len());
    for atoms in sets {
        ctx.check_cancelled()?;
        let _workspace = Reservation::new(&ctx, bytes)?;
        let problem = match settings.embedding {
            Embedding::Dmet { bath_threshold } => {
                dmet_problem(&ctx, reference, &ao_density, &atoms, bath_threshold)?
            }
            Embedding::Projection {
                low_level,
                level_shift,
            } => projection_problem(&ctx, reference, low_level, level_shift, &atoms, &settings)?,
        };
        let (region, energy) = region(&ctx, problem, &settings)?;
        let change = steps.last().map(|previous| energy - previous.energy);
        steps.push(Step {
            atoms,
            region,
            energy,
            change,
        });
    }

    let (embedding_error, embedding_error_basis) =
        embedding_term(&steps, reference.atoms, &settings);
    ctx.check_cancelled()?;
    Ok(PipelineResult {
        steps,
        embedding_error,
        embedding_error_basis,
        solver: settings.solver,
    })
}
