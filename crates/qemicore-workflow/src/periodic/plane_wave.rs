//! Plane-wave Kohn–Sham jobs on a periodic cell: the job layer of
//! `qemicore-pw` and `qemicore-wannier`.
//!
//! # How a job names the engine
//!
//! `method.method = "PW-DFT"` with `method.functional = "PBE"` or `"LDA"` —
//! or `"SCAN"`, the one functional of the kinetic-energy density the engine
//! runs, or the global hybrids `"PBE0"` and `"B3LYP"` (energies, forces and
//! stress, relaxations and bands), each
//! with the acknowledgements `cell.plane_wave` carries for it — a
//! `[cell]` block, and the structure as CIF or POSCAR in `mol.geom`. The
//! periodic family already selects its engine by a method name of its own
//! (`EWALD`, `PERIODIC-BADER`), and the functional is named the way a
//! molecular job names it. `method.basis` means nothing in plane waves: the
//! basis is `cell.plane_wave.cutoff_ha`. The canonical document writes
//! `"plane-waves"` there, and any other value than that or the schema default
//! is refused rather than accepted and discarded.
//!
//! # One door
//!
//! `validate_request` is called first by every entry point — `execute`,
//! `plan` and `settings::canonical_spec` — so a request is refused in the same
//! words on all three, before a run id exists. With
//! `refuse_cell_properties`, which the same entry points call after the
//! doors of the molecular methods, it refuses by name: every method but
//! `PW-DFT` on a cell that is not a point-charge or supplied-density job
//! (coupled cluster, a multireference method, an excited-state request and
//! an environment model are refused by their own doors, which name this
//! engine as the periodic one); hybrids but PBE0 and B3LYP, every meta-GGA
//! but SCAN, SCAN or a hybrid without
//! `cell.plane_wave.allow_functional_mismatch`, and a hybrid with phonons,
//! a density of states, downfolding, a dielectric tensor, G0W0 or a target;
//! a non-collinear ground state with any property but the energy
//! (`spinor`); a
//! Gaussian basis;
//! solvent, embedding, effective core potentials and every other control of
//! the molecular engines; properties only a molecule has; wires and isolated
//! cells; and elements without a bundled pseudopotential. A point-charge or
//! supplied-density job passes through untouched, so its document, identity
//! and result are what they were before this module existed.
//!
//! # Properties
//!
//! - `energy`: the self-consistent ground state. With `task.target` in
//!   meV/atom it is the measured `(cutoff, k-mesh)` ladder
//!   (`ladder`);
//! - `gradient`: forces on the atoms, and the stress of a bulk cell without a
//!   Hubbard term — always, because a derivative of the same converged state
//!   costs a fraction of it; where the engine has no stress its refusal is
//!   recorded in the block and as a warning;
//! - `optimize`: the cell and the atoms in it relaxed by `qemicore_opt::cell`
//!   from the engine's forces and stress (`relax`);
//! - `bands`: non-self-consistent bands on a path;
//! - `dos`: a Gaussian-broadened density of states on the self-consistent mesh;
//! - `downfold`: Wannier functions of a band group, their `H(R)`,
//!   interactions, and the model with its typed error terms (`downfold`);
//! - `phonons`: force constants differenced from displaced supercells by
//!   `qemicore_opt::phonons`, with the zone-centre modes, a dispersion, a
//!   density of states and harmonic thermodynamics (`phonons`); with
//!   `cell.phonons.method = "dfpt"` the dynamical matrices on a wave-vector
//!   grid by perturbation theory instead, interpolated with the
//!   dipole–dipole term of a polar crystal (`phonons::dfpt`); opt-in on
//!   finite displacement, force constants fitted to a displacement design,
//!   the invariance conditions of a sheet, the amplitude rung, a
//!   quasi-harmonic scan, TDEP and the thermal conductivity
//!   (`phonons::extended`, `phonons::qha`);
//! - `dielectric`: the static macroscopic dielectric tensor of a bulk
//!   insulator in the random-phase approximation, with and without local
//!   fields (`dielectric`), or with `cell.dielectric.method = "dfpt"` the
//!   electronic `ε∞` and the Born charges by density-functional perturbation
//!   theory at Γ (`dfpt`), which `cell.phonons.born = "dfpt"` also feeds to
//!   the phonons' non-analytic term;
//! - `gw`: one-shot G₀W₀ quasiparticle energies of an insulator, research
//!   track (`quasiparticle`).
//!
//! `cell.spin = "noncollinear"` runs the energy with spinor bands — and on
//! it the forces and stress (`gradient`), relaxations (`optimize`) and
//! spinor band structures (`bands`) — and `cell.spin_orbit = true` adds
//! spin–orbit coupling through the bundled fully relativistic
//! pseudopotentials (`spinor`).
//!
//! # Which energy is reported
//!
//! `energy.total` is the internal energy for fixed occupations and the free
//! energy `F = E − σS` with any smearing: the engine's forces and stress are
//! derivatives of `F`, and its ladder compares `F`, so `F` is the one number
//! the job's energy, gradient and error terms are all about. The internal
//! energy and the `σ → 0` estimate are in the block beside it, and the block
//! says which was reported.
//!
//! # Error terms
//!
//! A ladder attaches its last cutoff step and its last mesh step as
//! [`TermKind::PlaneWaveCutoff`] and [`TermKind::KPoint`] terms: measured
//! differences of runs, which carry the `Calibrated` basis, and not
//! bounds — the last rung's own distance from convergence is not known. The
//! pseudopotential error is listed as omitted and the budget reports no
//! total. Without a ladder the cutoff and mesh errors are omitted too.
//!
//! `cell.budget` asks for the materials terms of `qemicore_resource`
//! (`budget`): the pseudopotential term calibrated on the ACWF all-electron
//! equations of state, or a named omission for an element outside the
//! calibration, and on a ladder the extrapolated distance of the last rung
//! from convergence along each axis that ran three or more rungs. Opt-in, so
//! every budget recorded without the block is unchanged.

use std::time::Instant;

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        cell::{CellPhononSpec, PlaneWaveLadderAxis, PlaneWavePlannedRung},
        error_term::{ConfidenceBasis, ErrorTerm, TermKind},
        job::JobSpec,
        plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument},
        result::{CalcResult, Energies, GradientBlock, PlanInfo, Status},
        version::PLAN_SCHEMA,
    },
    units::{Energy, Length},
};
use qemicore_pbc::{Crystal, kpoints, pseudo::library};
use qemicore_pw::{
    bands::Bravais,
    basis::{Cell, DenseGrid, Sphere},
    noncollinear,
    scf::{self, Ground, Symmetry},
    species::{Pseudopotentials, Species},
};
use serde_json::{Value, json};

use super::{formula, load};
use crate::execute::Exports;

mod budget;
mod defect;
mod dfpt;
mod dielectric;
mod downfold;
mod downfolding;
mod ladder;
mod phonons;
mod quasiparticle;
mod relax;
mod report;
mod resolve;
pub mod solvation;
mod spinor;

pub(crate) use resolve::Resolved;

/// The method name that selects the plane-wave engine.
pub const METHOD: &str = "PW-DFT";
/// Engine name recorded in a result's run block.
pub const ENGINE: &str = "native-plane-wave";
/// What the canonical document writes as `method.basis`.
pub const BASIS: &str = "plane-waves";
/// Functionals the engine is validated for, as `method.functional` names them.
pub const FUNCTIONALS: &[&str] = &["LDA", "PBE"];
/// Every `task.prop` of a plane-wave cell job.
pub const PROPERTIES: &[&str] = &[
    "energy",
    "gradient",
    "optimize",
    "bands",
    "dos",
    "downfold",
    "phonons",
    "dielectric",
    "gw",
    "qdet",
];
/// The properties only a cell has.
pub const CELL_PROPERTIES: &[&str] = &["bands", "dos", "downfold", "phonons", "dielectric", "qdet"];
/// Smearing schemes, as `cell.plane_wave.occupations.kind` names them.
pub const OCCUPATIONS: &[&str] = &[
    "fixed",
    "fermi_dirac",
    "gaussian",
    "methfessel_paxton",
    "cold",
];
/// Lattices with a tabulated standard k path.
pub const STANDARD_PATHS: &[&str] = &["cubic", "fcc", "bcc", "hexagonal"];
/// Interaction kinds of a downfold job.
pub const INTERACTIONS: &[&str] = &["none", "bare", "crpa", "rpa"];
/// Coulomb interactions of a downfold job's static elements.
pub const COULOMB: &[&str] = &["periodic", "slab"];
/// Files a downfold job can write beside its result.
pub const EXPORTS: &[&str] = &["hr_dat", "json"];
/// Largest eigenvalue record of a result: k points × spin channels × bands.
/// A larger one is refused before the run unless
/// `cell.plane_wave.eigenvalues = false` omits it.
pub const MAX_EIGENVALUES: usize = 65_536;
/// Largest number of k points of a path.
pub const MAX_PATH_POINTS: usize = 4096;
/// Default steps per leg of a standard path.
pub const DEFAULT_SUBDIVISIONS: u32 = 10;
/// Default samples of a density of states.
pub const DEFAULT_DOS_POINTS: u32 = 501;
/// Default margin of the automatic window of a density of states, in widths.
pub const DEFAULT_DOS_MARGIN: f64 = 5.0;
/// Default ratio of consecutive cutoff rungs of a ladder.
pub const DEFAULT_CUTOFF_FACTOR: f64 = 1.25;
/// Largest ratio of consecutive cutoff rungs.
pub const MAX_CUTOFF_FACTOR: f64 = 4.0;
/// Default divisions a mesh rung adds along every periodic axis: two keeps
/// the parity of the mesh, and with it whether the mesh holds Γ.
pub const DEFAULT_MESH_STEP: u32 = 2;
/// Default rung limit of each axis of a ladder, the first rung included.
pub const DEFAULT_MAX_RUNGS: u32 = 4;
/// Largest rung limit of each axis.
pub const MAX_RUNGS: u32 = 8;
/// What a budget of a plane-wave result never estimates.
pub const PSEUDOPOTENTIAL_OMISSION: &str = "pseudopotential error (frozen core and pseudisation against an all-electron calculation) is not calibrated for the bundled set; no total is reported";
/// What a budget omits when no ladder was run.
pub const CONVERGENCE_OMISSION: &str = "plane-wave cutoff and k-point sampling errors were not measured: the job pinned one (cutoff, k-mesh) and ran no task.target ladder";
/// What a budget omits for a property other than the energy.
pub const PROPERTY_OMISSION: &str = "the budget is about the energy only; no error is estimated for forces, stress, bands, densities of states or downfolded models beyond the terms their own blocks carry";
/// Pascals per Hartree/Bohr³, times 1e-9: GPa per atomic unit of stress.
pub const GPA_PER_HARTREE_PER_BOHR3: f64 = qemicore_common::units::JOULES_PER_HARTREE
    / (qemicore_common::units::METRES_PER_BOHR
        * qemicore_common::units::METRES_PER_BOHR
        * qemicore_common::units::METRES_PER_BOHR)
    * 1e-9;

pub(crate) fn invalid(field: &str, message: &str) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

pub(crate) fn unsupported(what: &str, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.into()),
    }
}

/// Resolve a plane-wave request: the document-level door of [`resolve`],
/// then the phonon and dielectric blocks, which are resolved in their own
/// modules.
fn resolved(spec: &JobSpec) -> Result<Resolved> {
    // A spinor run refuses every property but the energy before any
    // property's own block is asked for.
    spinor::refuse_properties(spec)?;
    let mut resolved = resolve::resolve(spec)?;
    spinor::resolve(&mut resolved)?;
    phonons::resolve(&mut resolved)?;
    dielectric::resolve(&mut resolved)?;
    quasiparticle::resolve(&mut resolved)?;
    defect::resolve(&mut resolved)?;
    Ok(resolved)
}

/// Whether the job names the plane-wave engine.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method.method.eq_ignore_ascii_case(METHOD)
}

/// Whether the job asks for files beside its result.
pub(crate) fn exports_requested(spec: &JobSpec) -> bool {
    requested(spec)
        && spec
            .cell
            .as_ref()
            .and_then(|c| c.downfold.as_ref())
            .and_then(|d| d.export.as_ref())
            .is_some_and(|e| !e.is_empty())
}

/// What a method other than the plane-wave one is, for its refusal on a cell.
fn method_class(method: &str) -> &'static str {
    let upper = method.to_ascii_uppercase();
    if upper.contains("CC") {
        "coupled cluster"
    } else if upper.contains("MP2") {
        "second-order perturbation theory"
    } else if ["CASSCF", "NEVPT2", "CASPT2", "SCI"].contains(&upper.as_str()) {
        "a multireference method"
    } else if ["HF", "RHF", "UHF", "ROHF"].contains(&upper.as_str()) {
        "Hartree–Fock, or a density functional on the molecular SCF,"
    } else {
        "this method"
    }
}

/// The plane-wave door: refuse, by name and before anything runs, every
/// request on a periodic cell that the plane-wave engine cannot answer. A
/// molecular job, and a point-charge or supplied-density cell job that
/// carries none of the plane-wave blocks, pass untouched.
///
/// # Errors
/// `UNSUPPORTED` or `INVALID_INPUT`, naming the plane-wave engine and the
/// member refused.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    // The second periodic engine's door, first: it refuses what it cannot
    // run and `cell.gaussian` on every other job, and its jobs carry none of
    // the plane-wave blocks, which it refuses itself.
    super::gaussian::validate_request(spec)?;
    if super::gaussian::requested(spec) {
        // The one plane-wave block that door does not list.
        if spec.cell.as_ref().is_some_and(|c| c.dielectric.is_some()) {
            return Err(invalid(
                "cell.dielectric",
                "read only by task.prop = \"dielectric\" of a plane-wave cell job (method.method = \"PW-DFT\"); a Gaussian periodic job would accept and discard it",
            ));
        }
        if let Some(cell) = spec.cell.as_ref() {
            for (member, present) in [
                ("spin", cell.spin.is_some()),
                ("moments", cell.moments.is_some()),
                ("spin_orbit", cell.spin_orbit.is_some()),
                ("gw", cell.gw.is_some()),
                ("qdet", cell.qdet.is_some()),
            ] {
                if present {
                    return Err(invalid(
                        &format!("cell.{member}"),
                        "read only by a plane-wave cell job (method.method = \"PW-DFT\"); a Gaussian periodic job would accept and discard it",
                    ));
                }
            }
        }
        return Ok(());
    }
    let Some(cell) = &spec.cell else {
        if requested(spec) {
            return Err(unsupported(
                "method.method = \"PW-DFT\" without a [cell] block: the plane-wave engine computes periodic cells",
                "add the cell block with cell.periodic and cell.plane_wave, and give the structure as CIF or POSCAR",
            ));
        }
        return Ok(());
    };
    if super::METHODS
        .iter()
        .any(|m| spec.method.method.eq_ignore_ascii_case(m))
    {
        for (member, present) in [
            ("plane_wave", cell.plane_wave.is_some()),
            ("bands", cell.bands.is_some()),
            ("dos", cell.dos.is_some()),
            ("ladder", cell.ladder.is_some()),
            ("wannier", cell.wannier.is_some()),
            ("downfold", cell.downfold.is_some()),
            ("dielectric", cell.dielectric.is_some()),
            ("budget", cell.budget.is_some()),
            ("spin", cell.spin.is_some()),
            ("moments", cell.moments.is_some()),
            ("spin_orbit", cell.spin_orbit.is_some()),
            ("gw", cell.gw.is_some()),
            ("qdet", cell.qdet.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &format!("cell.{member}"),
                    &format!(
                        "read only by the plane-wave engine (method.method = {METHOD:?}); a {} job would accept and discard it",
                        spec.method.method.to_ascii_uppercase()
                    ),
                ));
            }
        }
        return Ok(());
    }
    if !requested(spec) {
        // Another method on a cell: the doors of the molecular methods speak
        // first, and `refuse_cell_properties` refuses what they let through.
        return Ok(());
    }
    let resolved = resolved(spec)?;
    // The structure is parsed under a context of its own: the door has none,
    // and the text is bounded at 1 MiB by the resolution above.
    let ctx = Ctx::new();
    let (crystal, _) = load(&ctx, &resolved.spec)?;
    if defect::requested(&resolved) {
        // The defect's supercell is what the engine computes.
        let cell = defect::supercell(&ctx, &crystal, &resolved)?;
        geometry(&ctx, &cell.crystal, &resolved)?;
        return Ok(());
    }
    geometry(&ctx, &crystal, &resolved)?;
    solvation::admit(&crystal, &resolved)?;
    if spinor::requested(&resolved) {
        spinor::options(&resolved, &crystal)?;
    }
    if let Some(block) = &resolved.cell().budget {
        budget::admit(&ctx, &crystal, block)?;
    }
    // A phonon job's masses and supercell are fixed by the structure too.
    if resolved.spec.task.prop == phonons::PROPERTY {
        let block = phonons::block(&resolved)?;
        phonons::masses(&crystal, block)?;
        if !phonons::by_response(block) {
            phonons::charges(&crystal, block)?;
            phonons::supercell(&ctx, &crystal, block)?;
            phonons::reduction(&ctx, &crystal, block)?;
        }
    }
    Ok(())
}

/// Refuse a method of the molecular engines on a cell, and a property only a
/// cell has asked of a molecule. Called after the molecular doors, which
/// refuse the same request in their own words — naming their method, the
/// periodic route and this engine — when a method or model of theirs is
/// asked for.
///
/// # Errors
/// `UNSUPPORTED`, naming the property and the plane-wave engine.
pub(crate) fn refuse_cell_properties(spec: &JobSpec) -> Result<()> {
    if spec.cell.is_some()
        && !requested(spec)
        && !super::gaussian::requested(spec)
        && !super::METHODS
            .iter()
            .any(|m| spec.method.method.eq_ignore_ascii_case(m))
    {
        return Err(unsupported(
            &format!(
                "method.method = {:?} on a [cell] job: {} is not implemented for periodic cells; the periodic electronic engines are plane-wave Kohn–Sham DFT and the Gaussian Bloch HF, DFT and MP2 methods",
                spec.method.method,
                method_class(&spec.method.method)
            ),
            "use method.method = \"PW-DFT\" with method.functional = \"PBE\" or \"LDA\" and cell.plane_wave, or \"GTO-HF\", \"GTO-DFT\" or \"GTO-MP2\" with a Gaussian basis and cell.gaussian; EWALD and PERIODIC-BADER are the point-charge and supplied-density methods",
        ));
    }
    if spec.cell.is_none() && CELL_PROPERTIES.contains(&spec.task.prop.as_str()) {
        return Err(unsupported(
            &format!(
                "task.prop = {:?} without a [cell] block: it is a property of the plane-wave engine, computed for periodic cells",
                spec.task.prop
            ),
            "add the cell block and method.method = \"PW-DFT\"; a molecule has no bands, density of states, downfolded model, phonons or macroscopic dielectric tensor here",
        ));
    }
    Ok(())
}

/// What the structure and the settings fix before any grid is built.
struct Atoms {
    /// Bands per k point and spin.
    bands: usize,
    /// Spin channels.
    spins: usize,
    /// Nonlocal projector columns of the cell.
    projectors: usize,
    /// Electrons per cell.
    electrons: f64,
}

/// The self-consistency term of a budgeted plane-wave result: the gap between
/// the direct and Harris–Foulkes energies of the last cycle
/// ([`qemicore_pw::scf::Ground::scf_error`]), heuristic.
fn scf_term(ground: &Ground) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(
        TermKind::Numeric,
        ground.scf_error(),
        ConfidenceBasis::Heuristic,
    );
    term.source = Some(SCF_TERM_SOURCE.into());
    term
}

/// Source text of `scf_term`.
pub const SCF_TERM_SOURCE: &str = "self-consistency: |E_direct − E_Harris–Foulkes| of the last cycle, both second order in the density residual; heuristic, linear regime";

/// The potential of each distinct element, from the job's table
/// (`cell.plane_wave.pseudopotentials`); a set chosen for an element the cell
/// does not hold is refused, since it would be accepted and discarded.
fn chosen_species(ctx: &Ctx, numbers: &[u32], table: Pseudopotentials) -> Result<Vec<Species>> {
    for (z, _) in table.chosen() {
        if !numbers.contains(&z) {
            return Err(invalid(
                "cell.plane_wave.pseudopotentials",
                &format!(
                    "{} is not in the cell; a set chosen for an absent element would be accepted and discarded",
                    qemicore_mol::element::symbol(z)?
                ),
            ));
        }
    }
    numbers
        .iter()
        .map(|&z| Species::selected(ctx, z, table.get(z)))
        .collect()
}

/// The refusals that follow from the structure and need no grid: elements
/// without a bundled pseudopotential, a cutoff below a pseudopotential's low
/// hint that the job did not accept, and a standard path asked of a lattice
/// that is not in its setting,
/// a charge that leaves no electrons and more bands than the eigensolver
/// holds. The band count repeats the engine's own rule (the bands that hold
/// the majority-spin electrons, plus `extra_bands`), since the engine exposes
/// no planning entry point.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the filled-band count is positive and bounded by the valence charge of the cell"
)]
fn geometry(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Atoms> {
    for site in crystal.sites() {
        let symbol = qemicore_mol::element::symbol(site.z)?;
        if !library::SYMBOLS.contains(&symbol) {
            return Err(unsupported(
                &format!(
                    "element {symbol} in a plane-wave cell job: no bundled norm-conserving pseudopotential"
                ),
                "pseudopotentials beyond Ar not vendored: the embedded PseudoDojo 0.4 PBE scalar-relativistic set covers H to Ar",
            ));
        }
    }
    let mut numbers: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
    numbers.sort_unstable();
    numbers.dedup();
    let species = chosen_species(ctx, &numbers, resolved.settings.pseudopotentials)?;
    // The engine's own refusal, in its words, given before a run id exists
    // so that the plan refuses what the run would.
    let cutoff = resolved.settings.cutoff.as_hartree();
    if !resolved.settings.allow_low_cutoff {
        for s in &species {
            if let Some([low, normal, high]) = s.cutoff_hints
                && cutoff < low
            {
                return Err(unsupported(
                    &format!(
                        "cutoff {cutoff} Ha is below the pseudopotential source's low hint for {}: {low} Ha (normal {normal}, high {high}) in the plane-wave engine",
                        s.symbol
                    ),
                    "raise cell.plane_wave.cutoff_ha, or set cell.plane_wave.allow_low_cutoff to accept an unconverged basis with a warning",
                ));
            }
        }
    }
    let cell = resolved.cell();
    for path in [
        cell.bands.as_ref(),
        cell.downfold
            .as_ref()
            .and_then(|d| d.reference_path.as_ref()),
    ]
    .into_iter()
    .flatten()
    {
        report::path(crystal.lattice(), path)?;
    }
    let settings = &resolved.settings;
    let of = |z: u32| &species[numbers.binary_search(&z).unwrap_or(0)];
    let valence: f64 = crystal.sites().iter().map(|s| of(s.z).z_valence).sum();
    let projectors: usize = crystal
        .sites()
        .iter()
        .map(|s| {
            of(s.z)
                .projectors()
                .iter()
                .map(|p| 2 * p.l + 1)
                .sum::<usize>()
        })
        .sum();
    let electrons = valence - settings.charge;
    if !(electrons.is_finite() && electrons > 0.0) {
        return Err(invalid(
            "cell.plane_wave.charge",
            "the cell charge must leave a positive, finite electron count",
        ));
    }
    let (spins, moment) = match settings.spin {
        scf::Spin::Collinear {
            initial_moment,
            fixed_moment,
        } => (2, fixed_moment.unwrap_or(initial_moment).abs()),
        _ => (1, 0.0),
    };
    // Spinor states hold one electron each (`qemicore_pw::noncollinear`).
    let majority = if settings.spin == scf::Spin::NonCollinear {
        electrons
    } else {
        0.5 * (electrons + moment)
    };
    let bands = (majority - 1e-9).ceil().max(1.0) as usize + settings.extra_bands;
    if bands > qemicore_pw::davidson::MAX_BANDS {
        return Err(unsupported(
            &format!("{bands} bands per k point in the plane-wave engine"),
            &format!(
                "the block eigensolver stops at {} bands; reduce cell.plane_wave.extra_bands or the cell",
                qemicore_pw::davidson::MAX_BANDS
            ),
        ));
    }
    if resolved.spec.task.prop == dielectric::PROPERTY && !dielectric::uses_dfpt(resolved) {
        dielectric::check_bands(&dielectric::sampling(resolved, electrons), electrons)?;
    }
    Ok(Atoms {
        bands,
        spins,
        projectors,
        electrons,
    })
}

/// The identity-bearing document of a plane-wave job.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolved(spec).map(|resolved| resolved.spec)
}

/// The Bravais lattice a standard path names.
pub(crate) fn bravais(name: &str) -> Bravais {
    match name {
        "fcc" => Bravais::FaceCentredCubic,
        "bcc" => Bravais::BodyCentredCubic,
        "hexagonal" => Bravais::Hexagonal,
        _ => Bravais::Cubic,
    }
}

/// Every rung the ladder of a job with a target may run, in order: the
/// first, the cutoff axis at the first mesh, then the mesh axis. Mesh rungs
/// are listed at the first cutoff and run at the cutoff that passed.
pub(crate) fn planned_rungs(resolved: &Resolved) -> Vec<PlaneWavePlannedRung> {
    let Some(ladder) = resolved.ladder() else {
        return Vec::new();
    };
    let base = resolved.block();
    let periodic = resolved.cell().periodic;
    let factor = ladder.cutoff_factor.unwrap_or(DEFAULT_CUTOFF_FACTOR);
    let step = ladder.mesh_step.unwrap_or(DEFAULT_MESH_STEP);
    let mut rungs = vec![PlaneWavePlannedRung {
        axis: PlaneWaveLadderAxis::Base,
        cutoff_ha: base.cutoff_ha,
        divisions: base.kmesh.divisions,
    }];
    let mut cutoff = base.cutoff_ha;
    for _ in 1..ladder.max_cutoff_rungs.unwrap_or(DEFAULT_MAX_RUNGS) {
        cutoff *= factor;
        rungs.push(PlaneWavePlannedRung {
            axis: PlaneWaveLadderAxis::Cutoff,
            cutoff_ha: cutoff,
            divisions: base.kmesh.divisions,
        });
    }
    let mut divisions = base.kmesh.divisions;
    for _ in 1..ladder.max_mesh_rungs.unwrap_or(DEFAULT_MAX_RUNGS) {
        for (n, open) in divisions.iter_mut().zip(periodic) {
            if open {
                *n += step;
            }
        }
        rungs.push(PlaneWavePlannedRung {
            axis: PlaneWaveLadderAxis::Kmesh,
            cutoff_ha: base.cutoff_ha,
            divisions,
        });
    }
    rungs
}

/// What a job needs, sized from the structure before anything is computed.
pub(crate) struct Need {
    /// Points of the density grid at the largest planned cutoff.
    pub grid: [usize; 3],
    /// Plane waves at Γ at the largest planned cutoff.
    pub plane_waves: usize,
    /// k points of the largest planned mesh after reduction.
    pub kpoints: usize,
    /// Bands per k point and spin.
    pub bands: usize,
    /// Spin channels.
    pub spins: usize,
    /// Nonlocal projector columns of the cell.
    pub projectors: usize,
    /// Bytes of the arrays the estimate counts.
    pub required_bytes: u64,
    /// The planned rungs of a ladder; empty without a target.
    pub rungs: Vec<PlaneWavePlannedRung>,
    /// The sampling of a dielectric job and the plane waves of its
    /// dielectric matrix at `q = 0`.
    dielectric: Option<(dielectric::Sampling, usize)>,
}

/// Size the job from the structure, refuse what exceeds a ceiling of the
/// engine or the memory budget, and return the sizes.
///
/// The band count repeats the engine's own rule (the bands that hold the
/// majority-spin electrons, plus `extra_bands`), since the engine exposes no
/// planning entry point. The byte count covers the wavefunctions of every k
/// point and spin, the nonlocal projectors, one eigensolver search space,
/// the fields on the density grid with the mixing history; for a downfold
/// job, the Bloch states of the full mesh and the Wannier functions on the
/// supercell grid; and for a dielectric job, the Bloch states of its mesh
/// and one dense dielectric matrix per mesh point. FFT scratch, the
/// per-thread copies of the eigensolver and the result document are not
/// counted: it is an admission estimate, not a forecast of resident memory.
///
/// # Errors
/// Refuses more bands than the eigensolver's ceiling or than plane waves, a
/// grid or sphere beyond the engine's ceilings, an eigenvalue record above
/// [`MAX_EIGENVALUES`], and an estimate above the memory budget.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "counts bounded by the engine ceilings checked here; the filled-band count is positive and bounded by the valence charge"
)]
pub(crate) fn admission(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Need> {
    ctx.check_cancelled()?;
    let Atoms {
        bands,
        spins,
        projectors,
        electrons,
    } = geometry(ctx, crystal, resolved)?;
    let settings = &resolved.settings;
    let rungs = planned_rungs(resolved);
    let cutoff = rungs
        .iter()
        .map(|r| r.cutoff_ha)
        .fold(settings.cutoff.as_hartree(), f64::max);
    let divisions = rungs
        .last()
        .map_or(settings.kmesh.divisions, |r| r.divisions);
    let cell = Cell::new(*crystal.lattice());
    let grid = DenseGrid::new(ctx, &cell, &cell, cutoff)?;
    let plane_waves = Sphere::new(ctx, &cell, &cell, &grid, [0.0; 3], cutoff)?.len();
    if bands > plane_waves {
        return Err(invalid(
            "cell.plane_wave.cutoff_ha",
            &format!(
                "{bands} bands need more than the {plane_waves} plane waves this cutoff gives at Γ"
            ),
        ));
    }
    let mut mesh = settings.kmesh;
    mesh.divisions = divisions;
    let kpoints = match settings.symmetry {
        Symmetry::TimeReversal => {
            kpoints::build(ctx, crystal, mesh, &[], true, Length::bohr(1e-6))?
                .points()
                .len()
        }
        Symmetry::SpaceGroup => qemicore_pw::symmetry::run(ctx, crystal, grid.dims(), mesh)?
            .points()
            .len(),
    };
    let record = kpoints.saturating_mul(spins).saturating_mul(bands);
    if resolved.block().eigenvalues.unwrap_or(true) && record > MAX_EIGENVALUES {
        return Err(unsupported(
            &format!(
                "an eigenvalue record of {record} values ({kpoints} k points × {spins} spin channel(s) × {bands} bands) in a plane-wave result"
            ),
            &format!(
                "the result carries at most {MAX_EIGENVALUES}; set cell.plane_wave.eigenvalues = false to omit the record, which is never truncated"
            ),
        ));
    }
    let complex = 16_u64;
    let (nk, ns, nb, npw, ng) = (
        kpoints as u64,
        spins as u64,
        bands as u64,
        plane_waves as u64,
        grid.len() as u64,
    );
    let states = nk * ns * nb * npw * complex;
    let nonlocal = nk * projectors as u64 * npw * complex;
    let search = 2 * settings.davidson.subspace_factor as u64 * nb * npw * complex;
    let fields = ng * 8 * (4 + 3 * ns + 2 * ns * settings.mixing.history as u64);
    let mut required = states
        .saturating_add(nonlocal)
        .saturating_add(search)
        .saturating_add(fields);
    if let Some(wannier) = &resolved.cell().wannier {
        let points: u64 = wannier.mesh.iter().map(|n| u64::from(*n)).product();
        let functions = wannier
            .trials
            .iter()
            .map(|t| {
                if matches!(
                    t,
                    qemicore_common::schema::cell::WannierTrialSpec::Sp3 { .. }
                ) {
                    4
                } else {
                    1
                }
            })
            .sum::<u64>();
        let bloch = points * u64::from(wannier.bands) * npw * complex;
        let functions_on_grid = functions * ng * points * complex;
        required = required
            .saturating_add(bloch)
            .saturating_add(functions_on_grid);
        // The imaginary-frequency grid holds every frequency's dense factors
        // and polarisation at once: the count `frequency::run` admits, at
        // the dielectric plane waves of Γ for every mesh point. A smeared
        // ground state may be a metal, whose grid goes to `spectral::run`,
        // which admits `size·40` beside each matrix; the real axis always
        // does.
        if let Some(downfold) = resolved.cell().downfold.as_ref()
            && let Some(screening) = downfold.screening.as_ref()
        {
            let size =
                Sphere::new(ctx, &cell, &cell, &grid, [0.0; 3], screening.cutoff_ha)?.len() as u64;
            let smeared = !matches!(
                settings.occupations,
                qemicore_pw::occupations::Occupations::Fixed
            );
            // Its imaginary frequencies go to the spectral module whenever
            // the frequency module refuses its ω > 0: a full RPA, or a Fermi
            // surface outside the target.
            let metal_path = smeared;
            if let Some(frequencies) = downfold.frequencies.as_ref() {
                let vectors = if metal_path { 40 } else { 32 };
                let per_frequency = points.saturating_mul(size * size * complex + size * vectors);
                required = required
                    .saturating_add(per_frequency.saturating_mul(2 * frequencies.len() as u64));
            }
            if let Some(frequencies) = downfold.real_frequencies.as_ref() {
                let per_frequency = points.saturating_mul(size * size * complex + size * 40);
                required = required
                    .saturating_add(per_frequency.saturating_mul(2 * frequencies.len() as u64));
            }
        }
        // The downfolding term's solver, run after the model.
        if let Some(block) = resolved
            .cell()
            .budget
            .as_ref()
            .and_then(|b| b.downfolding.as_ref())
        {
            let functions = resolved
                .cell()
                .wannier
                .as_ref()
                .map_or(0, downfolding::functions);
            required = required.saturating_add(downfolding::required_bytes(block, functions));
        }
    }
    let mut dielectric_need = None;
    if resolved.spec.task.prop == dielectric::PROPERTY && !dielectric::uses_dfpt(resolved) {
        let sampling = dielectric::sampling(resolved, electrons);
        // One band above the sum is solved too (`dielectric::check_multiplets`).
        let solved = sampling.bands + 1;
        if solved > plane_waves {
            return Err(invalid(
                "cell.dielectric.bands",
                &format!(
                    "{solved} bands (the sum and the one above it) need more than the {plane_waves} plane waves this cutoff gives at Γ"
                ),
            ));
        }
        let size = Sphere::new(ctx, &cell, &cell, &grid, [0.0; 3], sampling.cutoff)?.len() as u64;
        let points = sampling.mesh.iter().map(|n| *n as u64).product::<u64>();
        // The Bloch states of the mesh, one dense dielectric matrix per mesh
        // point, and the head's per-point wings.
        let states = points * solved as u64 * npw * complex;
        let matrices = points * size * size * complex;
        let wings = points * size * 3 * complex;
        required = required
            .saturating_add(states)
            .saturating_add(matrices)
            .saturating_add(wings);
        dielectric_need = Some((sampling, size as usize));
    }
    ctx.memory().check(required)?;
    Ok(Need {
        grid: grid.dims(),
        plane_waves,
        kpoints,
        bands,
        spins,
        projectors,
        required_bytes: required,
        rungs,
        dielectric: dielectric_need,
    })
}

/// The displaced supercell of a phonon job: its resolved controls, its size,
/// and the method's own workspace.
struct Displaced {
    resolved: Resolved,
    atoms: usize,
    need: Need,
    workspace: u64,
    /// The space-group reduction, when `cell.phonons.symmetry` asks for it.
    reduction: Option<phonons::Reduction>,
    /// Ground states of displaced supercells the method will ask for.
    evaluations: usize,
}

/// Size the supercell of a phonon job by the same admission as any ground
/// state — its ceilings and the memory budget — or `None` for every other
/// job.
fn phonon_need(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Option<Displaced>> {
    if resolved.spec.task.prop != phonons::PROPERTY {
        return Ok(None);
    }
    let block = phonons::block(resolved)?;
    phonons::masses(crystal, block)?;
    if phonons::by_response(block) {
        // The quadrupoles enter the long-range term, which only a polar
        // crystal (more than one element) has here.
        if block.quadrupoles.is_some() && !phonons::polar(crystal) {
            return Err(unsupported(
                "dynamical quadrupoles (cell.phonons.quadrupoles) on a crystal of one element",
                "the quadrupoles enter the long-range (dipole-dipole) term of the interpolation, which is built only for a cell of more than one element, with the Born charges and ε∞ of the field response; a cell of one element is interpolated as short-ranged. Remove the block",
            ));
        }
        // No supercell: the responses run on the primitive cell's ground
        // state, which the job's own admission sizes.
        return Ok(None);
    }
    phonons::charges(crystal, block)?;
    let supercell = resolve::resolve(&phonons::supercell_document(resolved, block))?;
    let (cell, built) = phonons::supercell(ctx, crystal, block)?;
    let reduction = phonons::reduction(ctx, crystal, block)?;
    let mut need = admission(ctx, &built, &supercell)?;
    // A quasi-harmonic scan computes the same supercell at every volume; the
    // largest holds the most plane waves, so it is admitted as well.
    if let Some(scan) = &block.qha {
        let v0 = crystal.lattice().volume_bohr3();
        if let Some(largest) = phonons::qha::volumes(scan, v0)
            .into_iter()
            .reduce(f64::max)
            .filter(|v| *v > v0)
        {
            let (expanded, _) = phonons::qha::scaled(ctx, crystal, largest)?;
            let (_, built) = phonons::supercell(ctx, &expanded, block)?;
            let larger = admission(ctx, &built, &supercell)?;
            if larger.required_bytes > need.required_bytes {
                need = larger;
            }
        }
    }
    let workspace = phonons::workspace_bytes(
        crystal.sites().len(),
        cell.atoms(),
        block,
        reduction.as_ref(),
    );
    ctx.memory()
        .check(need.required_bytes.saturating_add(workspace))?;
    let planned = reduction
        .as_ref()
        .map_or(6 * crystal.sites().len(), |r| r.plan.evaluations);
    let evaluations = phonons::extended::evaluations(block, crystal.sites().len(), planned);
    Ok(Some(Displaced {
        resolved: supercell,
        atoms: cell.atoms(),
        need,
        workspace,
        reduction,
        evaluations,
    }))
}

fn info(resolved: &Resolved, need: Option<&Need>) -> PlanInfo {
    let block = resolved.block();
    let d = block.kmesh.divisions;
    let mut rationale = format!(
        "pinned: plane-wave Kohn–Sham DFT with the bundled norm-conserving pseudopotentials, task.prop = {}",
        resolved.spec.task.prop
    );
    if let Some(target) = resolved.target {
        let rungs = need.map_or_else(|| planned_rungs(resolved), |n| n.rungs.clone());
        let listed: Vec<String> = rungs
            .iter()
            .map(|r| {
                format!(
                    "({} Ha, {}×{}×{})",
                    r.cutoff_ha, r.divisions[0], r.divisions[1], r.divisions[2]
                )
            })
            .collect();
        rationale = format!(
            "measured ladder <- target {target} meV/atom on the free energy: the cutoff axis then the mesh axis, each until its last step is within half the target; planned rungs {} (mesh rungs run at the cutoff that passed)",
            listed.join(" → ")
        );
    }
    PlanInfo {
        level: format!(
            "{}/PW({} Ha, {}×{}×{})",
            resolved.spec.method.functional, block.cutoff_ha, d[0], d[1], d[2]
        ),
        rationale,
        contract: None,
    }
}

/// Plan a plane-wave job: the canonical document, the sizes, the memory
/// estimate and the ceilings, without computing a ground state.
///
/// # Errors
/// As [`validate_request`] and [`admission`], plus cancellation.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    let resolved = resolved(spec)?;
    let (crystal, _) = load(ctx, &resolved.spec)?;
    let need = need_of(ctx, &crystal, &resolved)?;
    let displaced = phonon_need(ctx, &crystal, &resolved)?;
    let rungs = if need.rungs.is_empty() {
        String::new()
    } else {
        format!(
            " A ladder runs between 3 and {} ground states, each rung after the first started from the one before it; the sizes above are those of the largest planned rung.",
            need.rungs.len()
        )
    };
    Ok(PlanDocument {
        ecp: None,
        x2c: None,
        schema: PLAN_SCHEMA.into(),
        run_id: resolved.spec.content_hash()?.short(),
        formula: formula(&crystal)?,
        plan: info(&resolved, Some(&need)),
        basis: BasisNeed {
            name: BASIS.into(),
            functions: need.plane_waves,
            auxiliary_functions: None,
        },
        memory: MemoryNeed {
            fock: "not_applicable/plane-waves".into(),
            dense_bytes: 0,
            fitted_bytes: None,
            required_bytes: displaced.as_ref().map_or(need.required_bytes, |d| {
                need.required_bytes.max(d.need.required_bytes).saturating_add(d.workspace)
            }),
            ceiling_bytes: ctx.memory().limit(),
            fits: true,
            dense_fits: true,
        },
        cost: CostEstimate::NotYet {
            not_yet: format!(
                "No calibrated timing model of the plane-wave engine. One self-consistency cycle applies the Hamiltonian to N_k·N_spin·N_bands vectors several times, each application two FFTs on the density grid plus the projector sums, and orthogonalises: O(N_k N_spin N_b (N_grid log N_grid + N_proj N_pw) + N_k N_spin N_b² N_pw). Here N_k = {}, N_spin = {}, N_b = {}, N_pw = {} at Γ, N_proj = {}, N_grid = {}×{}×{}.{rungs} The memory figure counts the wavefunctions, projectors, one eigensolver search space and the grid fields with the mixing history; FFT scratch and per-thread eigensolver copies are not counted, so it is an admission estimate and not a forecast of resident memory.",
                need.kpoints,
                need.spins,
                need.bands,
                need.plane_waves,
                need.projectors,
                need.grid[0],
                need.grid[1],
                need.grid[2]
            ) + &need.dielectric.as_ref().map_or_else(String::new, |(sampling, size)| {
                format!(
                    " The dielectric tensor adds non-self-consistent Bloch states of {} bands on the {}×{}×{} mesh ({} points), the k·p head and wings, and the independent-particle polarisation on every point of that mesh: O(N_q N_k N_occ N_empty N_G N_pw) for the matrix elements and N_q dense {size}×{size} matrices at a dielectric cutoff of {} Ha; the memory figure counts the states and the matrices.",
                    sampling.bands,
                    sampling.mesh[0],
                    sampling.mesh[1],
                    sampling.mesh[2],
                    sampling.mesh.iter().product::<usize>(),
                    sampling.cutoff
                )
            }) + &displaced.as_ref().map_or_else(String::new, |d| {
                let fitted = phonons::block(&resolved).ok().and_then(|b| b.regression.as_ref());
                let count = match fitted {
                    Some(asked) if asked.design.as_deref() == Some(phonons::extended::RANDOM) => {
                        "the configurations of the random design, fitted by least squares,".to_owned()
                    }
                    Some(_) => "the 6·N_prim configurations of the systematic design, fitted by least squares,".to_owned(),
                    None => d.reduction.as_ref().map_or_else(
                        || "6·N_prim".to_owned(),
                        |r| {
                            format!(
                                "the {} symmetry-inequivalent displacements of the {} space-group operations ({} without them), so",
                                r.plan.displacements.len(),
                                r.plan.operations,
                                r.plan.full_evaluations
                            )
                        },
                    ),
                };
                format!(
                    " Phonons add {count} = {} ground states of the {}-atom supercell, each on its own k mesh ({} k points, {} bands, {} plane waves at Γ, grid {}×{}×{}), started from the previous one; the memory figure is the larger of the primitive and the supercell ground state's, plus the force-constant and mesh workspace of the method ({} bytes).",
                    d.evaluations,
                    d.atoms,
                    d.need.kpoints,
                    d.need.bands,
                    d.need.plane_waves,
                    d.need.grid[0],
                    d.need.grid[1],
                    d.need.grid[2],
                    d.workspace
                ) + &phonons::block(&resolved).map_or_else(|_| String::new(), |b| extended_cost(b, d.evaluations))
            }) + &dfpt_phonon_cost(&resolved),
        },
        calibration: Vec::new(),
        spec: resolved.spec,
    })
}

/// What the opt-in members of a finite-displacement phonon job add to the
/// plan's cost statement, given the engine calls of one set of force
/// constants; empty without them.
fn extended_cost(block: &CellPhononSpec, evaluations: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if block.convergence.is_some() {
        let _ = write!(
            out,
            " The amplitude rung computes the force constants once more at the second amplitude: {evaluations} more ground states of the supercell."
        );
    }
    if let Some(asked) = &block.tdep {
        let per = asked.count as usize * (1 + usize::from(asked.pairs.unwrap_or(true)));
        let iterations = asked.max_iterations.unwrap_or(1) as usize;
        let _ = write!(
            out,
            " TDEP draws {per} configurations per iteration for at most {iterations} iterations: up to {} more ground states of the supercell.",
            per * iterations
        );
    }
    if block.conductivity.is_some() {
        out += " The conductivity calls no engine: its cost is the triplet sum over the square of its mesh.";
    }
    if let Some(scan) = &block.qha {
        let volumes = scan
            .volumes_bohr3
            .as_ref()
            .map_or_else(|| scan.volume_count.unwrap_or(0) as usize, Vec::len);
        let _ = write!(
            out,
            " The quasi-harmonic scan repeats the phonons at {volumes} volumes ({} ground states of the supercell){}; the memory figure admits the supercell at the largest volume.",
            volumes * evaluations,
            if scan.relax.unwrap_or(true) {
                ", each after relaxing the internal coordinates of the primitive cell at that volume (a few primitive ground states each)"
            } else {
                ", each after one primitive ground state at that volume"
            }
        );
    }
    out
}

/// What a DFPT phonon job adds to the plan's cost statement; empty for
/// every other job.
fn dfpt_phonon_cost(resolved: &Resolved) -> String {
    let Some(block) = resolved
        .cell()
        .phonons
        .as_ref()
        .filter(|b| resolved.spec.task.prop == phonons::PROPERTY && phonons::by_response(b))
    else {
        return String::new();
    };
    let grid = block.q_grid.unwrap_or([1; 3]);
    let quadrupoles = block.quadrupoles.as_ref().map_or_else(String::new, |q| {
        let richardson = q.richardson.unwrap_or(true);
        format!(
            " the dynamical quadrupoles add {} finite-q responses per primitive-cell atom (nine directions in q, each at h{}, times 3 displacements), each on the states of k expanded in k's plane waves;",
            phonons::dfpt::quadrupole_responses(1, richardson),
            if richardson { " and 2h" } else { "" }
        )
    });
    format!(
        " DFPT phonons add 3·N_prim self-consistent linear responses at each wave vector of the {}×{}×{} grid ({} in all, a wave vector whose negative was computed taken as its conjugate), each a Sternheimer solve over the occupied states recomputed at k and k+q on the primitive cell, and for a cell of more than one element the zone-centre field response for the Born charges and ε∞;{quadrupoles} the memory figure does not count the response workspace.",
        grid[0],
        grid[1],
        grid[2],
        grid.iter().product::<u32>()
    )
}

/// The warning code of one of the engine's own warnings.
fn warning_code(message: &str) -> &'static str {
    if message.starts_with("cutoff ") {
        "PLANE_WAVE_LOW_CUTOFF"
    } else if message.contains("pseudopotential was generated with")
        || message.contains("pseudopotentials generated with another functional")
    {
        "PLANE_WAVE_FUNCTIONAL_MISMATCH"
    } else if message.contains("core kinetic-energy density") {
        "PLANE_WAVE_CORE_KINETIC_MODEL"
    } else if message.contains("sensitive to the density grid") {
        "PLANE_WAVE_GRID_SENSITIVITY"
    } else if message.contains("Gaussian ionic charges")
        || message.contains("in a dielectric without an electrolyte")
    {
        "PLANE_WAVE_SOLVATION"
    } else {
        "PLANE_WAVE_WARNING"
    }
}

fn not_converged(ground: &Ground, stage: &str) -> QError {
    QError::ScfNoConvergence {
        iterations: u32::try_from(ground.history.len()).unwrap_or(u32::MAX),
        residual: ground
            .history
            .last()
            .map_or(f64::NAN, |cycle| cycle.density_residual),
        threshold: ground.settings().density_tolerance,
        stage: stage.into(),
    }
}

/// The error of a spinor cycle that stopped at its iteration limit.
pub(super) fn spinor_not_converged(ground: &noncollinear::Ground, stage: &str) -> QError {
    QError::ScfNoConvergence {
        iterations: u32::try_from(ground.history.len()).unwrap_or(u32::MAX),
        residual: ground
            .history
            .last()
            .map_or(f64::NAN, |cycle| cycle.density_residual),
        threshold: ground.settings().density_tolerance,
        stage: stage.into(),
    }
}

/// The gradient block of analytic forces: their negative.
fn analytic_gradient(forces: &qemicore_pw::forces::Forces) -> GradientBlock {
    let components: Vec<[f64; 3]> = forces.total.iter().map(|f| f.map(|x| -x)).collect();
    GradientBlock {
        charges: None,
        learned: None,
        retained: None,
        max_component: components
            .iter()
            .flatten()
            .fold(0.0_f64, |largest, x| largest.max(x.abs())),
        net: forces.net.map(|x| -x),
        components,
        method: "analytic".into(),
        step: None,
    }
}

/// A job of a non-collinear ground state ([`spinor`]): its block, warnings,
/// diagnostics and energy, written into `result`, with the forces and stress
/// (`gradient`), the relaxation (`optimize`) or the spinor band structure
/// (`bands`) the job asks for.
///
/// # Errors
/// The engine's refusals and a cycle that does not converge (after the
/// block is attached).
#[allow(clippy::too_many_lines)] // The ground state, then one arm per property.
fn spinor_ground(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
    result: &mut CalcResult,
) -> Result<()> {
    let prop = resolved.spec.task.prop.as_str();
    let mut relaxed = None;
    let ground = if prop == "optimize" {
        let outcome = spinor::relax(ctx, crystal, resolved)?;
        relaxed = Some((
            outcome.forces,
            outcome.stress,
            outcome.record,
            outcome.failure,
        ));
        outcome.ground
    } else {
        spinor::run(ctx, crystal, resolved)?
    };
    let mut block = spinor::record(&ground, resolved, crystal)?;
    for message in &block.warnings {
        result.warnings.push(Warning {
            code: warning_code(message).into(),
            severity: Severity::Warning,
            stage: "plane_wave/noncollinear".into(),
            message: message.clone(),
        });
    }
    result.diag.converged = ground.converged;
    result.diag.iterations = u32::try_from(ground.history.len()).unwrap_or(u32::MAX);
    result.diag.residual = block.history.last_density_residual;
    if let [gap] = block.gaps.as_slice()
        && !gap.metallic
    {
        result.diag.homo = Some(gap.valence_maximum_ha);
        result.diag.lumo = Some(gap.conduction_minimum_ha);
    }
    let mut omitted = vec![PSEUDOPOTENTIAL_OMISSION.to_string()];
    omitted.extend(ground.omitted.iter().cloned());
    omitted.push(CONVERGENCE_OMISSION.into());
    if prop != "energy" {
        omitted.push(PROPERTY_OMISSION.into());
    }
    if !ground.converged {
        let error = spinor_not_converged(&ground, "plane_wave/noncollinear");
        result.plane_wave = Some(block);
        return Err(error);
    }
    let functional = resolved.functional.as_ref();
    let mut failure = None;
    let stress_refused = |result: &mut CalcResult, text: String| {
        result.warnings.push(Warning {
            code: "PLANE_WAVE_STRESS_UNAVAILABLE".into(),
            severity: Severity::Warning,
            stage: "plane_wave/stress".into(),
            message: text,
        });
    };
    match prop {
        "optimize" => {
            let (forces, stress, record, missed) =
                relaxed.expect("an optimisation returns its relaxation");
            result.gradient = Some(analytic_gradient(&forces));
            block.forces = Some(report::forces(&forces, false));
            block.stress = stress.as_ref().map(|s| report::stress(s, false, false));
            if let Some(text) = &record.stress_unavailable {
                stress_refused(result, text.clone());
                block.stress_refusal = Some(text.clone());
            }
            block.relaxation = Some(record);
            failure = missed;
        }
        "gradient" => {
            let forces = qemicore_pw::forces::run_noncollinear(ctx, &ground)?;
            result.gradient = Some(analytic_gradient(&forces));
            block.forces = Some(report::forces(&forces, false));
            match qemicore_pw::stress::run_noncollinear(ctx, functional, &ground) {
                Ok(stress) => block.stress = Some(report::stress(&stress, false, false)),
                Err(refusal @ QError::Unsupported { .. }) => {
                    let text = refusal.to_string();
                    stress_refused(result, text.clone());
                    block.stress_refusal = Some(text);
                }
                Err(error) => return Err(error),
            }
        }
        "bands" => {
            let path = resolved
                .cell()
                .bands
                .as_ref()
                .expect("resolution requires cell.bands for task.prop = bands");
            block.band_structure = Some(report::spinor_band_structure(ctx, &ground, path)?);
        }
        _ => {}
    }
    let reported = if block.reported == "free" {
        block.energies.free
    } else {
        block.energies.total
    };
    result.plane_wave = Some(block);
    if let Some(error) = failure {
        // A relaxation that stopped at a limit: the structure it reached is
        // reported, and the job fails with the driver's error.
        return Err(error);
    }
    result.energy = Energies {
        total: reported,
        scf: reported,
        nuclear: f64::NAN,
        correlation: None,
    };
    result.unc.omitted = omitted;
    result.status = if result.warnings.is_empty() {
        Status::Ok
    } else {
        Status::Warn
    };
    result.error = None;
    ctx.check_cancelled()
}

/// The sizes a job is admitted for: those of the defect's supercell for a
/// defect job, of the cell otherwise.
///
/// # Errors
/// As [`admission`] and [`defect::supercell`].
fn need_of(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Need> {
    if defect::requested(resolved) {
        let cell = defect::supercell(ctx, crystal, resolved)?;
        return admission(ctx, &cell.crystal, resolved);
    }
    admission(ctx, crystal, resolved)
}

/// The defect job ([`defect`]): the supercell's ground state as the block,
/// its energy as the result's, and the embedding in `plane_wave.qdet`.
///
/// # Errors
/// The engine's and the pipeline's refusals; a cycle that does not converge
/// (after the block is attached).
fn defect_ground(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
    result: &mut CalcResult,
) -> Result<()> {
    let cell = defect::supercell(ctx, crystal, resolved)?;
    let (ground, embedded) = defect::run(ctx, &cell, resolved)?;
    let mut block = report::block(&ground, resolved);
    for message in &block.warnings {
        result.warnings.push(Warning {
            code: warning_code(message).into(),
            severity: Severity::Warning,
            stage: "plane_wave/scf".into(),
            message: message.clone(),
        });
    }
    result.diag.converged = ground.converged;
    result.diag.iterations = u32::try_from(ground.history.len()).unwrap_or(u32::MAX);
    result.diag.residual = block.history.last_density_residual;
    let mut omitted = vec![PSEUDOPOTENTIAL_OMISSION.to_string()];
    omitted.extend(ground.omitted.iter().cloned());
    omitted.push(CONVERGENCE_OMISSION.into());
    omitted.push(PROPERTY_OMISSION.into());
    let reported = if block.reported == "free" {
        block.energies.free
    } else {
        block.energies.total
    };
    block.qdet = Some(Box::new(embedded));
    result.plane_wave = Some(block);
    result.energy = Energies {
        total: reported,
        scf: reported,
        nuclear: f64::NAN,
        correlation: None,
    };
    result.unc.omitted = omitted;
    result.status = if result.warnings.is_empty() {
        Status::Ok
    } else {
        Status::Warn
    };
    result.error = None;
    ctx.check_cancelled()
}

/// Run a plane-wave job.
///
/// A request the door refuses, a structure that does not parse, a ceiling or
/// the memory budget exceeded, and cancellation are errors, as they are for
/// `plan`. What the engine refuses once it runs — a cycle that does not
/// converge, a target the ladder cannot reach — is a failed result that
/// carries what was computed.
///
/// # Errors
/// As [`validate_request`] and [`admission`], plus cancellation.
#[allow(clippy::too_many_lines)] // One arm per property, each a few engine calls and their record.
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    ctx.check_cancelled()?;
    let resolved = resolved(spec)?;
    let (crystal, cell_result) = load(ctx, &resolved.spec)?;
    let need = need_of(ctx, &crystal, &resolved)?;
    let displaced = phonon_need(ctx, &crystal, &resolved)?;
    let id = resolved.spec.content_hash()?.short();
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.),
        formula(&crystal)?,
        unsupported("plane-wave calculation not completed", "internal"),
    );
    result.run.engine = ENGINE.into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    result.plan = info(&resolved, Some(&need));
    result.cell = Some(cell_result);
    let mut exports = Exports::default();
    let functional = resolved.functional.as_ref();
    // The stress block carries its exact-exchange part for a hybrid only,
    // and every block its continuum part for a solvated job only.
    let hybrid = functional.exact_exchange() != 0.0;
    let solvated = resolved.settings.solvation.is_some();
    let prop = resolved.spec.task.prop.as_str();

    let calculation = (|| -> Result<()> {
        if spinor::requested(&resolved) {
            return spinor_ground(ctx, &crystal, &resolved, &mut result);
        }
        if defect::requested(&resolved) {
            return defect_ground(ctx, &crystal, &resolved, &mut result);
        }
        let mut relaxed = None;
        let mut fixed = None;
        let (ground, climbed) = match resolved.target {
            Some(target) => {
                let climb = ladder::climb(ctx, &crystal, &resolved, target)?;
                (climb.ground, Some((climb.record, climb.failure)))
            }
            None if prop == "optimize" => {
                let outcome = relax::relax(ctx, &crystal, &resolved)?;
                relaxed = Some((
                    outcome.forces,
                    outcome.stress,
                    outcome.record,
                    outcome.failure,
                ));
                (outcome.ground, None)
            }
            None if solvation::fixed_requested(&resolved) => {
                let (grand, record) = solvation::run_fixed(ctx, &crystal, &resolved)?;
                fixed = Some(record);
                (grand.ground, None)
            }
            None => (
                scf::run(ctx, &crystal, functional, &resolved.settings)?,
                None,
            ),
        };
        let mut block = report::block(&ground, &resolved);
        for message in &block.warnings {
            result.warnings.push(Warning {
                code: warning_code(message).into(),
                severity: Severity::Warning,
                stage: "plane_wave/scf".into(),
                message: message.clone(),
            });
        }
        result.diag.converged = ground.converged;
        result.diag.iterations = u32::try_from(ground.history.len()).unwrap_or(u32::MAX);
        result.diag.residual = block.history.last_density_residual;
        if let [gap] = block.gaps.as_slice()
            && !gap.metallic
        {
            result.diag.homo = Some(gap.valence_maximum_ha);
            result.diag.lumo = Some(gap.conduction_minimum_ha);
        }
        let mut omitted = vec![PSEUDOPOTENTIAL_OMISSION.to_string()];
        // The engine's own list of what this run approximates without an
        // estimate: empty for LDA and PBE, and for a functional of the
        // kinetic-energy density the functional mismatch and the core
        // kinetic-energy model it was told to accept.
        omitted.extend(ground.omitted.iter().cloned());
        let mut failure = None;
        if let Some((record, missed)) = climbed {
            if missed.is_none() && ground.converged {
                result.unc.terms = ladder::terms(&record);
            } else {
                omitted.push(CONVERGENCE_OMISSION.into());
            }
            failure = missed;
            block.ladder = Some(record);
        } else {
            omitted.push(CONVERGENCE_OMISSION.into());
        }
        if let Some(asked) = &resolved.cell().budget {
            result.unc.terms.push(scf_term(&ground));
            let reached = block.ladder.as_ref().filter(|record| record.reached);
            block.budget = Some(budget::attach(
                ctx,
                &crystal,
                resolved.settings.pseudopotentials,
                asked,
                reached,
                &mut result.unc.terms,
                &mut omitted,
            )?);
        }
        if prop != "energy" {
            omitted.push(PROPERTY_OMISSION.into());
        }
        if !ground.converged {
            result.plane_wave = Some(block);
            return Err(not_converged(&ground, "plane_wave/scf"));
        }
        // The continuum's decomposition at the converged density, its
        // certificate in the budget and its model-form error named; the
        // grand-canonical loop's record, whose miss is the job's failure.
        if solvated {
            let reported = if block.reported == "free" {
                block.energies.free
            } else {
                block.energies.total
            };
            let computed = solvation::block(ctx, &crystal, &ground, &resolved, reported)?;
            result.unc.terms.push(solvation::poisson_term(&computed));
            omitted.push(solvation::MODEL_FORM_OMISSION.into());
            block.solvation = Some(Box::new(computed));
        }
        if let Some(record) = fixed {
            failure = solvation::fixed_failure(&record);
            block.fixed_potential = Some(Box::new(record));
        }
        if let Some((forces, stress, record, missed)) = relaxed {
            // The gradient an optimisation reports is its final one.
            let components: Vec<[f64; 3]> = forces.total.iter().map(|f| f.map(|x| -x)).collect();
            result.gradient = Some(GradientBlock {
                charges: None,
                learned: None,
                retained: None,
                max_component: components
                    .iter()
                    .flatten()
                    .fold(0.0_f64, |largest, x| largest.max(x.abs())),
                net: forces.net.map(|x| -x),
                components,
                method: "analytic".into(),
                step: None,
            });
            block.forces = Some(report::forces(&forces, solvated));
            block.stress = stress.as_ref().map(|s| report::stress(s, hybrid, solvated));
            if let Some(text) = &record.stress_unavailable {
                result.warnings.push(Warning {
                    code: "PLANE_WAVE_STRESS_UNAVAILABLE".into(),
                    severity: Severity::Warning,
                    stage: "plane_wave/stress".into(),
                    message: text.clone(),
                });
                block.stress_refusal = Some(text.clone());
            }
            block.relaxation = Some(record);
            failure = missed;
        }
        match prop {
            "gradient" => {
                let forces = qemicore_pw::forces::run(ctx, &ground)?;
                let components: Vec<[f64; 3]> =
                    forces.total.iter().map(|f| f.map(|x| -x)).collect();
                result.gradient = Some(GradientBlock {
                    charges: None,
                    learned: None,
                    retained: None,
                    max_component: components
                        .iter()
                        .flatten()
                        .fold(0.0_f64, |largest, x| largest.max(x.abs())),
                    net: forces.net.map(|x| -x),
                    components,
                    method: "analytic".into(),
                    step: None,
                });
                block.forces = Some(report::forces(&forces, solvated));
                match qemicore_pw::stress::run(ctx, functional, &ground) {
                    Ok(stress) => block.stress = Some(report::stress(&stress, hybrid, solvated)),
                    Err(refusal @ QError::Unsupported { .. }) => {
                        let text = refusal.to_string();
                        result.warnings.push(Warning {
                            code: "PLANE_WAVE_STRESS_UNAVAILABLE".into(),
                            severity: Severity::Warning,
                            stage: "plane_wave/stress".into(),
                            message: text.clone(),
                        });
                        block.stress_refusal = Some(text);
                    }
                    Err(error) => return Err(error),
                }
            }
            "bands" => {
                let path = resolved
                    .cell()
                    .bands
                    .as_ref()
                    .expect("resolution requires cell.bands for task.prop = bands");
                block.band_structure = Some(report::band_structure(ctx, &ground, path)?);
            }
            "dos" => {
                let controls = resolved
                    .cell()
                    .dos
                    .as_ref()
                    .expect("resolution requires cell.dos for task.prop = dos");
                block.dos = Some(report::density_of_states(ctx, &ground, controls)?);
            }
            "phonons" if phonons::by_response(phonons::block(&resolved)?) => {
                let block_spec = phonons::block(&resolved)?;
                // A polar crystal's charges and ε∞, from the zone-centre field
                // response of this ground state.
                let charges = if phonons::polar(&crystal) {
                    let response = dfpt::run(ctx, &ground, &resolved, phonons::PROPERTY)?;
                    let charges = phonons::computed_charges(&response);
                    block.dfpt = Some(response);
                    Some(charges)
                } else {
                    None
                };
                let computed =
                    phonons::run_dfpt(ctx, &ground, &crystal, &resolved, block_spec, charges)?;
                for message in &computed.warnings {
                    result.warnings.push(Warning {
                        code: phonons::PHONON_WARNING.into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/phonons".into(),
                        message: message.clone(),
                    });
                }
                block.dfpt_phonons = Some(computed);
            }
            "phonons" => {
                let block_spec = phonons::block(&resolved)?;
                let supercell = displaced.as_ref().ok_or_else(|| QError::Internal {
                    location: "plane_wave::execute".into(),
                    message: "a phonon job reached its stage without its supercell".into(),
                })?;
                let (_, source) = phonons::masses(&crystal, block_spec)?;
                let outcome = phonons::run(
                    ctx,
                    &crystal,
                    block_spec,
                    &supercell.resolved,
                    supercell.reduction.as_ref(),
                )?;
                let computed = &outcome.phonons;
                // Supplied charges, or with born = "dfpt" those of the field
                // response of this primitive cell's ground state.
                let charges = if block_spec.born.is_some() {
                    let response = dfpt::run(ctx, &ground, &resolved, phonons::PROPERTY)?;
                    let charges = phonons::computed_charges(&response);
                    block.dfpt = Some(response);
                    Some(charges)
                } else {
                    phonons::charges(&crystal, block_spec)?
                };
                let zone_centre = match charges {
                    Some(dielectric) => {
                        phonons::zone_centre(ctx, computed, &dielectric, block_spec)?
                    }
                    None => Vec::new(),
                };
                for message in &computed.warnings {
                    result.warnings.push(Warning {
                        code: phonons::PHONON_WARNING.into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/phonons".into(),
                        message: message.clone(),
                    });
                }
                let mut elements: Vec<u32> = crystal.sites().iter().map(|s| s.z).collect();
                elements.sort_unstable();
                elements.dedup();
                if elements.len() > 1 {
                    result.warnings.push(Warning {
                        code: phonons::LO_TO_WARNING.into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/phonons".into(),
                        message: if zone_centre.is_empty() {
                            format!(
                                "a cell of {} elements may be polar, and these phonons omit the non-analytic term: {}",
                                elements.len(),
                                qemicore_opt::phonons::OMITTED[0]
                            )
                        } else {
                            format!(
                                "a cell of {} elements may be polar: the non-analytic term of the {} charges is in plane_wave.phonons.zone_centre only, and the gamma modes, dispersion, mesh, density of states and thermodynamics omit it: {}",
                                elements.len(),
                                if block_spec.born.is_some() {
                                    "DFPT"
                                } else {
                                    "supplied"
                                },
                                qemicore_opt::phonons::non_analytic::OMITTED[0]
                            )
                        },
                    });
                }
                let mut record = phonons::record(
                    computed,
                    block_spec,
                    &supercell.resolved,
                    source,
                    supercell.reduction.as_ref(),
                    &zone_centre,
                    &outcome.extras,
                );
                if let Some((effective, _)) = &outcome.extras.tdep
                    && !effective.converged
                {
                    result.warnings.push(Warning {
                        code: phonons::extended::TDEP_WARNING.into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/phonons/tdep".into(),
                        message: format!(
                            "the TDEP loop stopped after {} iterations with a last frequency change of {:.4} cm^-1, above its tolerance: the effective force constants are those of the last fit, and that change is their self-consistency error",
                            effective.iterations.len(),
                            effective.iterations.last().map_or(0.0, |i| i.change)
                                * qemicore_common::units::WAVENUMBERS_PER_HARTREE
                        ),
                    });
                }
                if let Some(invariance) = &record.invariance
                    && invariance.relative_change > phonons::extended::INVARIANCE_CHANGE
                {
                    result.warnings.push(Warning {
                        code: phonons::extended::INVARIANCE_WARNING.into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/phonons/invariance".into(),
                        message: format!(
                            "the invariance conditions changed the force constants by {:.1}% of their norm (largest change {:.3e} Hartree/Bohr^2), more than the {:.0}% that corrects noise: the supercell is too small to hold the conditions, or the sheet is not at its equilibrium lattice parameter (the zero-stress conditions assert it); the frequencies are those of the corrected constants",
                            100.0 * invariance.relative_change,
                            invariance.largest_change,
                            100.0 * phonons::extended::INVARIANCE_CHANGE
                        ),
                    });
                }
                // The amplitude rung's measured terms join the budget only
                // when the rung was asked for.
                if let Some(rung) = &record.amplitude_convergence {
                    result.unc.terms.extend(rung.terms.iter().cloned());
                }
                if block_spec.qha.is_some() {
                    let scan = phonons::qha::run(
                        ctx,
                        &crystal,
                        &resolved,
                        block_spec,
                        &supercell.resolved,
                    )?;
                    if let Some(reason) = &scan.refused {
                        result.warnings.push(Warning {
                            code: phonons::qha::QHA_WARNING.into(),
                            severity: Severity::Warning,
                            stage: "plane_wave/phonons/qha".into(),
                            message: format!(
                                "the quasi-harmonic scan reports its volumes and no state: {reason}"
                            ),
                        });
                    }
                    record.qha = Some(scan);
                }
                block.phonons = Some(record);
            }
            "downfold" => {
                let built = downfold::build(ctx, &ground, &resolved, &id)?;
                let grid = built.result.frequency.as_ref().map(|f| &f.warnings);
                let real = built.result.real_axis.as_ref().map(|f| &f.warnings);
                let metal = built.result.imaginary_axis.as_ref().map(|f| &f.warnings);
                let refused =
                    built.result.static_refusal.as_ref().map(|refusal| {
                        vec![format!("{} {refusal}", downfold::METAL_STATIC_STATEMENT)]
                    });
                for message in built
                    .result
                    .warnings
                    .iter()
                    .chain(grid.into_iter().flatten())
                    .chain(real.into_iter().flatten())
                    .chain(metal.into_iter().flatten())
                    .chain(refused.iter().flatten())
                {
                    result.warnings.push(Warning {
                        code: downfold::warning_code(message).into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/downfold".into(),
                        message: message.clone(),
                    });
                }
                if !built.result.localisation.converged {
                    result.warnings.push(Warning {
                        code: "WANNIER_NOT_CONVERGED".into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/downfold".into(),
                        message: "the spread minimisation stopped at its iteration limit; the functions, their Hamiltonian and interactions are those of the last step".into(),
                    });
                }
                if let Some(asked) = resolved
                    .cell()
                    .budget
                    .as_ref()
                    .and_then(|b| b.downfolding.as_ref())
                {
                    let attached = downfolding::attach(
                        ctx,
                        asked,
                        &built.result,
                        &built.tight_binding,
                        &mut result.unc.terms,
                        &mut omitted,
                    )?;
                    for message in &attached.warnings {
                        result.warnings.push(Warning {
                            code: downfolding::WARNING.into(),
                            severity: Severity::Warning,
                            stage: "plane_wave/budget".into(),
                            message: message.clone(),
                        });
                    }
                    if let Some(budget) = block.budget.as_mut() {
                        budget.downfolding = attached.record;
                    }
                }
                exports.model_json = built.model_json;
                exports.hr_dat = built.hr_dat;
                block.downfold = Some(built.result);
            }
            "dielectric" if dielectric::uses_dfpt(&resolved) => {
                let computed = dfpt::run(ctx, &ground, &resolved, dielectric::PROPERTY)?;
                result.warnings.push(Warning {
                    code: dielectric::CONVERGENCE_WARNING.into(),
                    severity: Severity::Warning,
                    stage: "plane_wave/dfpt".into(),
                    message: format!(
                        "the electronic dielectric tensor and Born charges by DFPT at Γ on the ground state's {}×{}×{} mesh are not converged in the k mesh or the cutoff unless these inputs are: nothing here measures either, and ε∞ converges slowly with the mesh; the charge sum rule's defect is {:.3e} e, and nothing is imposed",
                        resolved.block().kmesh.divisions[0],
                        resolved.block().kmesh.divisions[1],
                        resolved.block().kmesh.divisions[2],
                        computed.neutrality_defect
                    ),
                });
                block.dfpt = Some(computed);
            }
            "gw" => {
                let computed = quasiparticle::run(ctx, &ground, &resolved)?;
                for message in &computed.warnings {
                    result.warnings.push(Warning {
                        code: "PLANE_WAVE_GW_WARNING".into(),
                        severity: Severity::Warning,
                        stage: "plane_wave/gw".into(),
                        message: message.clone(),
                    });
                }
                block.gw = Some(Box::new(computed));
            }
            "dielectric" => {
                let computed = dielectric::build(ctx, &ground, &resolved)?;
                result.warnings.push(Warning {
                    code: dielectric::CONVERGENCE_WARNING.into(),
                    severity: Severity::Warning,
                    stage: "plane_wave/dielectric".into(),
                    message: format!(
                        "the macroscopic dielectric tensor (RPA, no exchange–correlation kernel) on a {}×{}×{} mesh with {} bands and a {} Ha dielectric cutoff is {}",
                        computed.mesh[0],
                        computed.mesh[1],
                        computed.mesh[2],
                        computed.bands,
                        computed.cutoff_ha,
                        dielectric::CONVERGENCE
                    ),
                });
                block.dielectric = Some(computed);
            }
            _ => {}
        }
        let reported = if block.reported == "free" {
            block.energies.free
        } else {
            block.energies.total
        };
        result.plane_wave = Some(block);
        if let Some(error) = failure {
            return Err(error);
        }
        result.energy = Energies {
            total: reported,
            scf: reported,
            // Pseudopotential ions have no nuclear repulsion; their Ewald
            // energy is `plane_wave.energies.ewald`.
            nuclear: f64::NAN,
            correlation: None,
        };
        result.unc.omitted = omitted;
        result.status = if result.warnings.is_empty() {
            Status::Ok
        } else {
            Status::Warn
        };
        result.error = None;
        ctx.check_cancelled()
    })();
    if let Err(error) = calculation {
        if matches!(
            error,
            QError::Cancelled { .. } | QError::MemoryExceeded { .. }
        ) {
            return Err(error);
        }
        result.status = Status::Fail;
        result.error = Some(error);
        exports = Exports::default();
    }
    result.remediation = crate::remediation::suggest(&result, spec);
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok((result, exports))
}

/// Whether a stored result can answer a plane-wave request. The key already
/// holds every control; what is checked here is that the document is one
/// this module wrote and finished.
pub(crate) fn cache_is_current(result: &CalcResult) -> bool {
    result.status != Status::Fail && result.plane_wave.is_some() && result.diag.converged
}

/// The measured terms of a ladder: built here so that the kinds and the
/// basis are stated once.
pub(crate) fn measured_term(kind: TermKind, hartree: f64, source: String) -> ErrorTerm {
    let mut term = ErrorTerm::symmetric(kind, hartree, ConfidenceBasis::Calibrated);
    term.source = Some(source);
    term
}

/// What the capability document says of the plane-wave engine: every list
/// and ceiling read from the constants the door and the engines enforce.
#[allow(clippy::too_many_lines)] // One entry per capability, each read from a constant.
pub(crate) fn capabilities() -> Value {
    let defaults = scf::Settings::new(Energy::hartree(1.0), [1; 3]);
    // Built apart: the document below is deeper than one `json!` expands.
    let phonon_symmetry = json!({
        "spellings": phonons::SYMMETRY.map(|(name, _)| name),
        "default": "none, written as absent",
        "detection": "qemicore_pbc::spacegroup::detect at the engine's site tolerance, as cell.relax.symmetry = \"detect\"",
        "method": "qemicore_opt::phonons::symmetric: representatives of each orbit displaced along the axes their site groups need, the rest rebuilt by the operations",
        "result": "plane_wave.phonons.symmetry: operations, point group, full_evaluations, evaluations, symmetry_residual_bohr",
        "refused": "operations that do not map the supercell lattice onto itself (choose a supercell with the crystal's symmetry)"
    });
    let phonon_non_analytic = json!({
        "inputs": "born_charges (one 3x3 tensor per primitive-cell atom, field index first), epsilon_infinity (3x3), nac_directions (Cartesian): all three or none, supplied; or born = \"dfpt\" with nac_directions, the charges and ε∞ then computed by DFPT at Γ on the primitive cell (see dfpt)",
        "method": "qemicore_opt::phonons::non_analytic::run per direction, at its default neutrality settings",
        "max_neutrality_defect": qemicore_opt::phonons::non_analytic::DEFAULT_MAX_NEUTRALITY_DEFECT,
        "max_directions": phonons::MAX_NAC_DIRECTIONS,
        "result": "plane_wave.phonons.zone_centre: one record per direction with the split modes, the analytic modes, the neutrality defect and correction, and the screening",
        "omitted": qemicore_opt::phonons::non_analytic::OMITTED
    });
    let phonon_extended = json!({
        "regression": {
            "field": "cell.phonons.regression",
            "method": "qemicore_opt::phonons::regression::run: force constants of orders 1 to 4 fitted by least squares in the space the space group, exchange symmetry and the sum rule allow",
            "designs": [phonons::extended::SYSTEMATIC, phonons::extended::RANDOM],
            "defaults": {"design": phonons::extended::SYSTEMATIC, "orders": [{"order": 2}], "ridge": 0.0, "pairs": true, "seed": phonons::extended::DEFAULT_SEED, "amplitude_bohr": "cell.phonons.step_bohr"},
            "required": "count with design = \"random\"",
            "max_configurations": qemicore_opt::phonons::regression::MAX_CONFIGURATIONS,
            "max_free_parameters": qemicore_opt::phonons::regression::MAX_FREE_PARAMETERS,
            "result": "plane_wave.phonons.regression: per-order counts, rank, condition number, force and residual RMS, relative residual, the largest standard error of a second-order force constant, the force at the undisplaced structure",
            "displaced_symmetry": phonons::DISPLACED_SYMMETRY
        },
        "invariance": {
            "field": "cell.phonons.invariance",
            "method": "qemicore_opt::phonons::invariance::run (acoustic sum, Born-Huang rotational, Huang equilibrium conditions; Lin, Ponce and Marzari 2022) on the second-order force constants",
            "applies_to": "a slab (exactly one open direction), which the block admits to a phonon job; the mesh takes one division and the path a zero coordinate along the open direction",
            "refused": "a bulk cell; beside qha (every volume but one is under stress)",
            "unchecked": "the stress of a slab, which the engine does not compute: the zero-stress conditions are the caller's assertion",
            "result": "plane_wave.phonons.invariance: the defects before and after, the largest and relative change, condition count and rank"
        },
        "convergence": {
            "field": "cell.phonons.convergence.amplitude_bohr",
            "method": "the force constants again at the second amplitude by the job's method, then qemicore_opt::phonons::convergence::compare_amplitudes at the supercell's commensurate wave vectors and on the job's mesh and temperatures",
            "budget": "the frequency term and one free-energy term per temperature, kind numeric, basis calibrated (a measured difference of two runs, not a bound), in unc.terms and plane_wave.phonons.amplitude_convergence.terms",
            "refused": "beside qha; an amplitude equal to the job's"
        },
        "qha": {
            "field": "cell.phonons.qha",
            "method": "the lattice scaled to each volume, the internal coordinates relaxed in the held cell (qemicore_opt::cell, as task.prop = \"optimize\" with strain_mask all six), the phonons by the job's method, then qemicore_opt::phonons::qha::run",
            "volumes": "volumes_bohr3, or volume_range (fractions of the input volume) with volume_count",
            "min_volumes": qemicore_resource::materials::eos::MIN_POINTS,
            "max_volumes": phonons::qha::MAX_VOLUMES,
            "volume_fractions": phonons::qha::VOLUME_FRACTIONS,
            "defaults": {"pressure_gpa": 0.0, "relax": true, "max_force_ha_per_bohr": qemicore_opt::cell::MAX_FORCE},
            "refusals_reported": "a volume with imaginary modes or a minimum outside the scanned volumes leaves states empty with refused set and the warning PHONON_QHA_REFUSED",
            "refused": "a slab; invariance, convergence, tdep and conductivity beside it",
            "result": "plane_wave.phonons.qha: per volume the energy, relaxation, Γ modes and thermodynamics; per temperature V(T), G, B_T (GPa), B', α, S, C_v, C_p, γ and the fit residual",
            "omitted": qemicore_opt::phonons::qha::OMITTED
        },
        "tdep": {
            "field": "cell.phonons.tdep",
            "method": "qemicore_opt::phonons::tdep::run from the job's harmonic force constants: configurations drawn from the current model at temperature_k, their forces fitted (second order, the job's sum rule and operations), mixed, until the commensurate frequencies settle",
            "required": "temperature_k and count",
            "defaults": {"max_iterations": qemicore_opt::phonons::tdep::DEFAULT_MAX_ITERATIONS, "mixing": qemicore_opt::phonons::tdep::DEFAULT_MIXING, "tolerance_cm1": qemicore_opt::phonons::tdep::DEFAULT_TOLERANCE_WAVENUMBER, "floor_cm1": qemicore_opt::phonons::tdep::DEFAULT_FLOOR_WAVENUMBER, "pairs": true, "quantum": true, "seed": phonons::extended::DEFAULT_SEED},
            "max_iterations": phonons::extended::MAX_TDEP_ITERATIONS,
            "result": "plane_wave.phonons.tdep: every iteration, the effective Γ modes and the last fit; the warning PHONON_TDEP_NOT_CONVERGED when the loop stops at its limit"
        },
        "conductivity": {
            "field": "cell.phonons.conductivity",
            "method": "qemicore_opt::phonons::conductivity::run: three-phonon linewidths and the relaxation-time conductivity, the Wigner coherence term with wigner = true",
            "required": "mesh and smearing_ha (no default), and cell.phonons.regression fitting order 3",
            "defaults": {"temperatures_k": "the positive members of cell.phonons.temperatures_k", "wigner": false},
            "max_points": qemicore_opt::phonons::conductivity::MAX_POINTS,
            "result": "plane_wave.phonons.conductivity: κ and the coherence term per temperature in W/(m K), excluded and unscattered modes",
            "omitted": qemicore_opt::phonons::conductivity::OMITTED
        }
    });
    let phonon_capabilities = json!({
        "driver": "qemicore_opt::phonons",
        "request": "task.prop = \"phonons\" with cell.phonons: supercell (diagonal repeats), mesh and broadening_ha required; step_bohr, acoustic_sum_rule, temperatures_k, path, sound_directions, masses_u, symmetry and the non-analytic inputs (born_charges, epsilon_infinity, nac_directions) optional; regression, invariance, convergence, qha, tdep and conductivity opt-in (see extended)",
        "extended": phonon_extended,
        "engine_calls": "6 N_prim ground states of the displaced supercell, or the symmetry-inequivalent displacements only with symmetry = \"detect\"",
        "symmetry": phonon_symmetry,
        "non_analytic": phonon_non_analytic,
        "kmesh_rule": phonons::KMESH_RULE,
        "displaced_symmetry": phonons::DISPLACED_SYMMETRY,
        "defaults": {
            "step_bohr": qemicore_opt::phonons::force_constants::DEFAULT_STEP,
            "acoustic_sum_rule": true,
            "temperatures_k": [0.0, qemicore_common::units::STANDARD_TEMPERATURE_KELVIN],
            "masses": "the element table (H to Ar)"
        },
        "min_broadening_ha": phonons::MIN_BROADENING_HA,
        "max_step_bohr": phonons::MAX_STEP_BOHR,
        "max_supercell_atoms": qemicore_opt::phonons::supercell::MAX_SUPERCELL_ATOMS,
        "max_dos_record": phonons::MAX_DOS_RECORD,
        "refused": "a slab (unless cell.phonons.invariance is given), a Hubbard term, a meta-GGA (SCAN) ground state, a mesh the supercell does not divide, a mesh that is not Γ-centred and unshifted",
        "polar_crystals": "not refused: without supplied charges no non-analytic term, so no LO-TO splitting; with them, the splitting at the zone centre only. Stated in the omitted list and, for a cell of more than one element, as the warning PHONON_NO_LO_TO_SPLITTING",
        "omitted": qemicore_opt::phonons::OMITTED,
        "result": "plane_wave.phonons; every other member of plane_wave describes the undisplaced primitive cell",
        "dfpt": {
            "request": "cell.phonons.method = \"dfpt\" with q_grid = [n1, n2, n3] (at most phonons::dfpt::MAX_Q_POINTS wave vectors), mesh and broadening_ha; acoustic_sum_rule, temperatures_k, path and masses_u optional; supercell, step_bohr, symmetry, sound_directions and the non-analytic inputs refused beside it",
            "max_q_points": phonons::dfpt::MAX_Q_POINTS,
            "engine_call": "qemicore_pw::dfpt::phonon::on_grid on the primitive ground state -> reciprocal::Sample {q, matrix} -> qemicore_opt::phonons::reciprocal::run (Settings.dielectric from the zone-centre dfpt::run Born charges and ε∞ for a cell of more than one element) -> reciprocal::solve at Γ and reciprocal::along the path",
            "mesh": "mesh, density of states and thermodynamics from the force constants only when there are no charges; for a polar crystal they are absent and plane_wave.dfpt_phonons.mesh_omitted says why",
            "default": "finite displacement (method absent or \"finite_displacement\")",
            "refused": "every ground state DFPT at Γ refuses (slab, spin, DFT+U, hybrid or meta-GGA, smearing, a space-group reduced mesh)",
            "result": "plane_wave.dfpt_phonons (and plane_wave.dfpt for the field response of a polar crystal)",
            "quadrupoles": {
                "request": "cell.phonons.quadrupoles = {step_per_bohr, richardson} (opt-in; an empty block takes the defaults) with method = \"dfpt\" on a cell of more than one element; refused on a cell of one element and on finite displacement",
                "defaults": {"step_per_bohr": qemicore_pw::dfpt::quadrupole::STEP, "richardson": true},
                "step_range_per_bohr": [phonons::dfpt::MIN_QUADRUPOLE_STEP, phonons::dfpt::MAX_QUADRUPOLE_STEP],
                "engine_call": "qemicore_pw::dfpt::quadrupole::run (Request::all) on the ground state of the field response -> reciprocal::Quadrupoles -> qemicore_opt::phonons::reciprocal::run_with_quadrupoles (dipole-quadrupole and quadrupole-quadrupole terms in the long-range part)",
                "cost": "9 directions x (2 with richardson) x 3 N_prim finite-q responses",
                "result": "plane_wave.dfpt_phonons.quadrupoles: tensors [atom][gamma][delta][beta] in e*Bohr, step_errors (Richardson change), largest_step_error, the Born-charge deviation from the field response, gap, residuals, omitted",
                "uncertainty": "each component's step error is reported in the block, not in the energy budget (it is not an energy)",
                "omitted": qemicore_pw::dfpt::quadrupole::OMITTED
            },
            "omitted": qemicore_pw::dfpt::phonon::OMITTED
        }
    });
    let exchange_defaults = qemicore_pw::exchange::Controls::default();
    let hybrid = json!({
        "functionals": resolve::HYBRIDS,
        "status": "runs, not validated: no bundled pseudopotential was generated with a hybrid",
        "method": "qemicore_pw::exchange: Fock exchange over FFT pair densities with the Spencer-Alavi truncated kernel, applied through Lin's adaptively compressed exchange (ACE) in an outer cycle around the density cycles",
        "requires": "cell.plane_wave.allow_functional_mismatch = true; refused from the door without it",
        "exchange": {
            "field": "cell.plane_wave.exchange",
            "tolerance_default_ha": exchange_defaults.tolerance,
            "max_cycles_default": exchange_defaults.max_cycles,
            "application": ["ace", "full"],
            "application_default": resolve::application_name(exchange_defaults.application),
            "identity": "resolved and written back on a hybrid job; refused on every other functional"
        },
        "properties": ["energy", "gradient", "optimize", "bands"],
        "derivatives": "forces (exact exchange adds no explicit ionic force) and stress with its exact-exchange part, plane_wave.stress.exact_exchange (absent for every other functional); relaxations walk both; bands by a per-k exchange cycle",
        "refused": "task.prop = phonons, dos, downfold, dielectric (RPA or DFPT) and gw; task.target (the ladder); a slab, DFT+U, space-group reduction and Methfessel-Paxton smearing (the engine's refusals)",
        "reported": "plane_wave.energies.exact_exchange (inside total), plane_wave.exchange (fraction, kernel, application, every outer cycle), the warning PLANE_WAVE_FUNCTIONAL_MISMATCH",
        "omitted_terms": [qemicore_pw::exchange::PSEUDOPOTENTIAL_OMISSION]
    });
    let mut document = json!({
        "method": METHOD,
        "engine": ENGINE,
        "request": "method.method = \"PW-DFT\", method.functional, cell.plane_wave; structure as CIF or POSCAR",
        "functionals": FUNCTIONALS,
        "functional_aliases": {"LDA": ["SVWN", "LSDA"]},
        "refused_functionals": "hybrids other than PBE0 and B3LYP (range-separated, long-range and nonlocal-correlation functionals), every meta-GGA but SCAN, composed method.xc, and every functional the engine is not validated for",
        "meta_gga": {
            "functional": resolve::SCAN,
            "status": "runs, not validated: no bundled pseudopotential was generated with it",
            "requires": "cell.plane_wave.allow_functional_mismatch = true; refused from the door without it",
            "core_kinetic": {
                "field": "cell.plane_wave.core_kinetic",
                "values": resolve::CORE_KINETIC.map(|(name, _)| name),
                "when": "a species with a nonlinear core correction: the engine refuses the run until one is named",
                "what": "stand-ins for the core kinetic-energy density the pseudopotential data does not carry; neither is a published scheme, and the error of neither is estimated"
            },
            "density_grid_factor": {
                "field": "cell.plane_wave.density_grid_factor",
                "default": defaults.density_grid_factor,
                "minimum_for_meta_gga": qemicore_pw::kinetic::MINIMUM_GRID_FACTOR,
                "applies_to": "every functional"
            },
            "identity": "the three controls enter the run id only when set",
            "reported": "the engine's warnings verbatim (PLANE_WAVE_FUNCTIONAL_MISMATCH, PLANE_WAVE_CORE_KINETIC_MODEL, PLANE_WAVE_GRID_SENSITIVITY) and its unestimated approximations in unc.omitted",
            "omitted_terms": [qemicore_pw::kinetic::FUNCTIONAL_MISMATCH_OMISSION, qemicore_pw::kinetic::CORE_KINETIC_OMISSION],
            "refused": ["a slab", "DFT+U", "a core-corrected species without core_kinetic", "what the engine and the downfolding refuse of a meta-GGA ground state, by name"]
        },
        "basis": BASIS,
        "method_basis": "refused unless left out or \"plane-waves\": the basis is cell.plane_wave.cutoff_ha",
        "elements": library::SYMBOLS,
        "pseudopotentials": "bundled norm-conserving, PseudoDojo 0.4 PBE scalar-relativistic; an LDA run on them carries a functional-mismatch warning",
        "periodicity": "three periodic axes (bulk) or exactly two (slab, with the dipole correction); wires and isolated cells are refused",
        "properties": PROPERTIES,
        "cell_only_properties": CELL_PROPERTIES,
        "refused_properties": "saddle, polarizability, hyperpolarizability, frequencies (molecular; phonons are task.prop = phonons), irc, neb, excitations, resource, dynamics",
        "optimize": {
            "driver": "qemicore_opt::cell",
            "request": "task.prop = \"optimize\" with the optional cell.relax block",
            "minimised": "the enthalpy E + pΩ, with E the free energy under smearing",
            "macro_cycles": "the cell is relaxed at a fixed set of plane waves, re-referenced and relaxed again until the lattice stops moving between references",
            "pulay_correction": false,
            "constraints": ["fixed_volume", "fixed_shape", "strain_mask", "fixed_ratios", "fixed_angles", "fixed_atoms", "symmetry"],
            "symmetry": {
                "field": "cell.relax.symmetry",
                "values": relax::SYMMETRY.map(|(name, _)| name),
                "default": "none",
                "detect": "the operations of the starting structure, found at the engine's site tolerance, held as constraints: displacements and strain projected onto what the group leaves invariant; the reduced variable count, the point group and the drift off the group are recorded under relaxation.symmetry",
                "drift_tolerance_bohr": qemicore_opt::cell::SYMMETRY_TOLERANCE,
                "on_drift": "the walk stops with an error; a structure that left its group is never symmetrised back",
                "mesh": "with cell.plane_wave.symmetry = \"space_group\" the engine reduces the mesh by the group it finds at each trial structure, and a trial where it finds fewer operations than are held is an error",
                "identity": "enters the run id only as \"detect\"",
                "start": "not symmetrised"
            },
            "slab_and_hubbard": "the atoms alone, in a held cell (strain_mask all six), from the forces; the record names the engine's refusal of the stress",
            "refused": "a cell free to move on a slab or with DFT+U (the engine has no stress for them), cell.plane_wave.symmetry = \"space_group\" without cell.relax.symmetry = \"detect\", task.target",
            "defaults": {
                "pressure_gpa": 0.0,
                "max_force_ha_per_bohr": qemicore_opt::cell::MAX_FORCE,
                "max_stress_gpa": qemicore_opt::cell::MAX_STRESS * qemicore_opt::cell::GPA_PER_ATOMIC_PRESSURE,
                "max_cycles": qemicore_opt::cell::MAX_CYCLES,
                "max_macro_cycles": qemicore_opt::cell::MAX_MACRO_CYCLES,
                "reference_tolerance": qemicore_opt::cell::REFERENCE_TOLERANCE
            },
            "max_atoms": qemicore_opt::cell::MAX_ATOMS
        },
        "occupations": OCCUPATIONS,
        "spin": ["unpolarised", "collinear (initial_moment, optional fixed_moment)", "noncollinear (cell.spin, cell.moments, cell.spin_orbit)"],
        "symmetry": ["time_reversal", "space_group"],
        "hubbard": {
            "max_shells": qemicore_pw::hubbard::MAX_SHELLS,
            "max_l": qemicore_pw::hubbard::MAX_L,
            "stress": false
        },
        "reported_energy": {"fixed": "total", "smearing": "free"},
        "gradient": {
            "forces": "Hartree/Bohr, analytic; result.gradient is their negative",
            "stress": "Hartree/Bohr³ and GPa, always for a bulk cell without a Hubbard term; a slab or a Hubbard term has none and the engine's refusal is recorded",
            "pulay_correction": false
        },
        "bands": {
            "standard_paths": STANDARD_PATHS,
            "default_subdivisions": DEFAULT_SUBDIVISIONS,
            "max_points": MAX_PATH_POINTS,
            "gap": "reported for fixed occupations over the sampled points only"
        },
        "dos": {
            "broadening": "gaussian",
            "default_points": DEFAULT_DOS_POINTS,
            "default_margin_widths": DEFAULT_DOS_MARGIN,
            "max_points": qemicore_pw::dos::MAX_POINTS,
            "tetrahedron": false
        },
        "accuracy_contract": {
            "target_unit": "meV/atom",
            "property": "energy",
            "compared_quantity": "free energy",
            "rule": "the cutoff axis at the first mesh, then the mesh axis at the cutoff that passed; each axis stops when its last step is within half the target, and fails TARGET_UNREACHABLE at its rung limit",
            "default_cutoff_factor": DEFAULT_CUTOFF_FACTOR,
            "max_cutoff_factor": MAX_CUTOFF_FACTOR,
            "default_mesh_step": DEFAULT_MESH_STEP,
            "default_max_rungs": DEFAULT_MAX_RUNGS,
            "max_rungs": MAX_RUNGS,
            "measured_terms": ["plane_wave_cutoff", "k_point"],
            "omitted_terms": [PSEUDOPOTENTIAL_OMISSION],
            "budget": false
        },
        "phonons": phonon_capabilities,
        "downfold": {
            "subspaces": ["isolated group", "entangled bands (disentangled)"],
            "trials": ["gaussian", "atomic", "sp3"],
            "interactions": INTERACTIONS,
            "screening": "static constrained RPA of an isolated band group (its own transitions removed) or of an entangled subspace (every transition weighted by 1 − p p′, Şaşıoğlu, Friedrich and Blügel 2011), and static RPA",
            "q0_treatment": "kp_head: the Q = 0 term screened by the k·p limit q → 0 of the constrained polarisation (pseudopotential velocity), recorded under interactions.screening.long_wavelength with the macroscopic tensors, ξ, ξ_ε, the shift and a heuristic spread; the q = 0 body averaged over directions, the odd wings of W dropped. thomas_fermi: a smeared metal that conducts in three directions (a full RPA, or a Fermi surface outside the target) has the Q = 0 term screened completely by its static limit, recorded under interactions.screening.thomas_fermi with D, D_eff, k_TF, the plasma eigenvalues, the shift −ξ, the cell term 1/(D_eff Ω_sc) and the spread; the q = 0 body the Schur complement of the diverging head",
            "q0_warnings": [downfold::Q0_SPREAD_WARNING, downfold::Q0_RAISED_WARNING, downfold::THOMAS_FERMI_WARNING],
            "entangled_record": "interactions.screening.projected: the bands with weight in the subspace, the mixed states and the reduced transitions",
            "coulomb": COULOMB,
            "slab_coulomb": "cell.downfold.coulomb = \"slab\": the static interactions of a sheet in a periodic cell with vacuum, with the interaction truncated at half the cell height along the third lattice vector (Ismail-Beigi 2006), the Q = 0 term by the two-dimensional Madelung constant and, screened, by the head averaged over the q = 0 cell; the largest density fraction beyond a quarter of the height is recorded as interactions.confinement (at most qemicore_wannier::interactions::SLAB_LEAK). Refused with frequencies or real_frequencies, on a mesh with more than one division along the third vector, a tilted third vector, and for a screening metal",
            "exports": EXPORTS,
            "max_mesh_points": qemicore_wannier::bloch::MAX_KPOINTS,
            "max_wannier": qemicore_wannier::overlaps::MAX_WANNIER,
            "refused": "spin-polarised and DFT+U ground states, slabs with an open direction (a sheet in a periodic cell with vacuum takes coulomb = \"slab\"); the static limit q → 0 of a metal that conducts in fewer than three directions, by the engine (a full RPA with frequencies goes on, see metals)"
        },
        "ceilings": {
            "bands": qemicore_pw::davidson::MAX_BANDS,
            "plane_waves": qemicore_pw::basis::MAX_PLANE_WAVES,
            "eigenvalue_record": MAX_EIGENVALUES
        },
        "defaults": {
            "extra_bands": defaults.extra_bands,
            "max_iterations": defaults.max_iterations,
            "energy_tolerance_ha": defaults.energy_tolerance,
            "density_tolerance": defaults.density_tolerance,
            "mixing": {
                "alpha": defaults.mixing.alpha,
                "kerker": defaults.mixing.kerker,
                "history": defaults.mixing.history
            },
            "davidson": {
                "max_iterations": defaults.davidson.max_iterations,
                "tolerance_ha": defaults.davidson.tolerance,
                "subspace_factor": defaults.davidson.subspace_factor
            },
            "kmesh_centering": "gamma",
            "occupations": "fixed",
            "symmetry": "time_reversal",
            "dipole_correction": defaults.dipole_correction,
            "allow_low_cutoff": defaults.allow_low_cutoff,
            "eigenvalues": true
        },
        "uncertainty_omissions": [PSEUDOPOTENTIAL_OMISSION, CONVERGENCE_OMISSION, PROPERTY_OMISSION],
        "cost_model": false,
        "cache": "the canonical document holds every control; a job with exports bypasses the cache"
    });
    // Sections of their own: the macro's recursion limit holds one document
    // of this size.
    document["hybrid"] = hybrid;
    document["downfold"]["metals"] = json!({
        "accepted": "a smeared ground state (Fermi-Dirac or Gaussian) carries its occupation function into the polarisation: a metal whose Fermi surface lies inside the target band group is screened, with the k·p limit q → 0 of the constrained polarisation; the static limit q → 0 of a metal that conducts in three directions (full RPA of a metal, or a Fermi surface outside the target) is its Thomas–Fermi limit, the Q = 0 term screened completely (q0_treatment = thomas_fermi)",
        "refused_by_the_engine": "the static limit q → 0 of a metal that conducts in fewer than three directions (a chain or slab across vacuum, a band without dispersion along an axis), and Methfessel-Paxton or cold smearing, whose occupations are not monotone",
        "frequencies_of_a_metal": "qemicore_wannier::frequency::run screens a metal at ω = 0 only and refuses ω > 0 by a message beginning with qemicore_wannier::crpa::METAL_LIMIT; the job then sends cell.downfold.frequencies to qemicore_wannier::spectral::run on the imaginary axis with the metal's Drude limit (plane_wave.downfold.imaginary_axis, in place of frequency), beside the static model",
        "full_rpa_with_frequencies": "accepted for a lower-dimensional metal too: the engine's static refusal is recorded (plane_wave.downfold.static_refusal, the static model then has no interactions) and cell.downfold.frequencies go to qemicore_wannier::spectral::run on the imaginary axis with the metal's Drude limit (plane_wave.downfold.imaginary_axis, in place of frequency); real_frequencies likewise (real_axis)",
        "zero_frequency": "the Drude head screens the Q = 0 term completely at ω = 0 only for a metal that conducts in three directions; one that does not is refused there by the engine, by name",
        "conducting_fraction": qemicore_wannier::spectral::CONDUCTING,
        "warnings": [downfold::METAL_WARNING, downfold::METAL_STATIC_WARNING, downfold::SPECTRAL_CROSSOVER_WARNING],
        "warning": downfold::METAL_WARNING
    });
    document["downfold"]["real_frequencies"] = json!({
        "request": "cell.downfold.real_frequencies (Hartree, finite, non-negative, strictly ascending) with the required cell.downfold.broadening_ha (η > 0, Hartree) and interactions = crpa or rpa; cell.downfold.frequency_bands is the band count (default screening.bands)",
        "max_frequencies": qemicore_wannier::polarisation::MAX_FREQUENCIES,
        "engine_call": "qemicore_wannier::spectral::run(Axis::Real { broadening }) on the main mesh with the static model's screening, cutoff, elements and shells, the Q = 0 term screened by the limit q → 0 (pseudopotential velocities), beside the static model, which it does not change",
        "result": "plane_wave.downfold.real_axis: per frequency the real and imaginary parts of U and U′ (density_ha, both orders), J (exchange_ha, both orders) and V(R), the dielectric treatment of the Q = 0 term (bare, real_tensor, isotropic with its anisotropy, screened_completely) with ε(z), ξ_ε and the shift; per run analytic (odd part, absorption, asymmetry), the Drude limit and the crossover v_F q_min",
        "conventions": "time dependence exp(−iωt), z = ω + iη, the retarded interaction; U(−ω) = U(ω)*, so ω ≥ 0 only; Im U_ii ≤ 0 except through a screened Q = 0 term of a supercell with a negative Madelung constant",
        "refused": "an anisotropic complex macroscopic tensor at ω > 0, a metal at ω = 0 that conducts in fewer than three directions, a band count that splits a degenerate multiplet, a degenerate Fermi-surface multiplet with a non-diagonal velocity, more frequencies than the ceiling; all by the engine, by name",
        "warnings": [downfold::SPECTRAL_ABSORPTION_WARNING, downfold::SPECTRAL_CROSSOVER_WARNING, downfold::Q0_RAISED_WARNING, downfold::METAL_WARNING],
        "not_offered": "analytic continuation in either direction, convergence sequences at ω ≠ 0, and the grid on cell.downfold.coarser_mesh"
    });
    document["downfold"]["frequencies"] = json!({
        "request": "cell.downfold.frequencies (Hartree, finite, non-negative, strictly ascending) with interactions = crpa or rpa; optional cell.downfold.frequency_bands (default screening.bands)",
        "max_frequencies": qemicore_wannier::polarisation::MAX_FREQUENCIES,
        "engine_call": "qemicore_wannier::frequency::run on the main mesh, beside the static model, which it does not change",
        "result": "plane_wave.downfold.frequency: per frequency U, U', J and V with the screening record (kind crpa_imaginary or rpa_imaginary), the odd part discarded, and analytic (imaginary part discarded, largest fall, remaining screening, the ω⁻² tail and its change)",
        "static_point": "ω = 0 equals the static screen at the same bands and cutoff, without the convergence sequences",
        "refused": "a band count that splits a degenerate multiplet at any mesh point (when the next band is computed), an odd part above the engine's tolerance (time-reversal-broken states), more frequencies than the ceiling",
        "odd_tolerance": qemicore_wannier::frequency::ODD_TOLERANCE,
        "multiplet_tolerance_ha": qemicore_wannier::frequency::MULTIPLET_TOLERANCE,
        "tail_fraction": qemicore_wannier::frequency::TAIL_FRACTION,
        "warnings": [downfold::FREQUENCY_FALL_WARNING, downfold::FREQUENCY_TAIL_WARNING, downfold::FREQUENCY_ODD_WARNING, downfold::METAL_WARNING],
        "metal_full_rpa": "a smeared metal whose ω > 0 the frequency module refuses (a message beginning with qemicore_wannier::crpa::METAL_LIMIT: a full RPA, or a Fermi surface outside the target) goes to qemicore_wannier::spectral::run on the imaginary axis instead (see metals), reported as imaginary_axis",
        "not_offered": "analytic continuation, convergence sequences at ω > 0, and the frequency grid on cell.downfold.coarser_mesh; real frequencies are cell.downfold.real_frequencies"
    });
    // A section of its own: the macro's recursion limit holds one document
    // of this size.
    document["budget"] = json!({
        "request": "cell.budget = {pseudopotential_quantile, extrapolate, downfolding}, each optional; opt-in, so a job without the block keeps its budget and its run id",
        "pseudopotential": {
            "engine_call": "qemicore_resource::materials::pseudopotential::run(elements, atoms, quantile)",
            "default_quantile": qemicore_resource::materials::pseudopotential::DEFAULT_QUANTILE,
            "basis": "heuristic: an order statistic of this engine's Δ against the ACWF all-electron equations of state, for energy differences between nearby volumes and structures",
            "unsupported_elements": "named in unc.omitted with the elements the calibration covers; never a zero term"
        },
        "extrapolate": {
            "forms": budget::FORMS,
            "fixed_power": "{\"fixed_power\": p}, p finite, above 0 and at most the engine's exponent ceiling",
            "max_exponent": qemicore_resource::materials::convergence::MAX_EXPONENT,
            "engine_call": "qemicore_resource::materials::convergence::run per ladder axis",
            "requires": "task.target (the ladder); refused without it",
            "min_rungs_per_axis": budget::MIN_RUNGS,
            "axes": "cutoff: the first rung and the cutoff rungs at the first mesh, parameter the cutoff in Hartree; kmesh: the last cutoff rung and the mesh rungs, parameter the divisions along the first grown direction",
            "beside": "the ladder's measured differences of the same kinds, which stay; a linear total of both over-counts the axis",
            "not_fitted": "a sequence the form does not fit, or an axis with fewer rungs, is named in unc.omitted with the reason"
        },
        "reported": "unc.terms (kinds pseudopotential, plane_wave_cutoff, k_point, downfolding) and plane_wave.budget: the order statistic, its rank, each axis's parameters, energies, limit and tail, and the downfolding term's model, uncertainties and sensitivities"
    });
    document["budget"]["downfolding"] = json!({
        "request": "cell.budget.downfolding = {solver, lattice, lx, ly, boundary, filling, bath_sites, cells, form, combination} on task.prop = \"downfold\" with interactions; solver \"ed\" needs lattice (chain or rectangle), lx (and ly) and filling [N↑, N↓], solver \"dmft_bethe\" takes bath_sites (default 3) and refuses the cluster members, solver \"kanamori\" needs filling and takes cells (default 1) and form (default full); each refuses the others' members",
        "solvers": downfolding::SOLVERS,
        "combinations": downfolding::COMBINATIONS,
        "default_combination": "linear",
        "engine_call": "qemicore_resource::materials::downfolding::run(model, [t, U], combination)",
        "model": "the downfold job's one-band model: t = −H(R) at the nearest-neighbour vectors (one real amplitude, within the stated spread), U the static on-site element; the Bethe lattice has D = 2|t| and μ = U/2",
        "hopping_spread": downfolding::HOPPING_SPREAD,
        "delta_u": {"sum": "linear", "terms": downfolding::U_TERMS, "absent_term": "adds nothing (a bare interaction has no screening terms)", "term_without_number": "the term is named in unc.omitted with that term's reason"},
        "delta_t": {"rule": "the larger of", "terms": downfolding::T_TERMS},
        "multi_orbital": "solver \"kanamori\" (see kanamori); with \"ed\" or \"dmft_bethe\" no number: the term is named in unc.omitted quoting the library's refusal of U′ and J",
        "kanamori": {
            "engine_call": "qemicore_resource::materials::downfolding::run_kanamori(cluster, filling, [t, U, U′, J], combination)",
            "cluster": "cells cells (default 1) along the first lattice vector, open at both ends, each holding every function of the model as the orbitals of one site: levels Re H_aa(0), bonds t = −Re H_ab(0) inside a cell and −Re H_ab(a₁) between neighbours; an imaginary part above hopping_spread of the largest, or an R = a₁ on the Wigner–Seitz boundary, is named in unc.omitted",
            "parameters": "U the mean on-site density–density element, U′ the mean off-diagonal one, J the mean off-diagonal exchange element (U′ = U − 2J not imposed), with the largest departure of an element from its mean as element_spread_ha; t the bonds shifted together (when the cluster has bonds); U′ and J only with more than one function",
            "uncertainties": downfolding::KANAMORI_UNCERTAINTY,
            "forms": downfolding::FORMS,
            "default_form": "full",
            "requires": "cell.downfold.exchange not false (J)",
            "energy": "per cell",
            "max_orbitals": "16 in all (cells × functions), the Fock engine's",
            "record": "plane_wave.budget.downfolding.kanamori: cells, orbitals, form, filling, bonds, U′, J, δU′, δJ, their source and element_spread_ha"
        },
        "runtime_refusals": "a level crossing inside the stencil, an unconverged DMFT loop and every other library refusal are named in unc.omitted; the job's result stands",
        "max_ed_dimension": qemicore_wannier::ed::MAX_DIMENSION,
        "max_parameters": qemicore_resource::materials::downfolding::MAX_PARAMETERS,
        "basis": "heuristic: the parameter errors propagated are measured differences and estimates, not bounds; the subspace truncation (downfolding.total) is not covered",
        "warning": downfolding::WARNING,
        "plan": "the solver's Lanczos workspace (the cluster's sector — for a Kanamori cluster of cells × functions orbitals — or the impurity's largest sector with the DMFT grids) is added to the plan's memory"
    });
    document["pseudopotential_collections"] = json!({
        "scalar_relativistic": library::COLLECTION,
        "fully_relativistic": library::FR_COLLECTION,
        "fully_relativistic_use": "loaded automatically by cell.spin_orbit = true and recorded as plane_wave.noncollinear.collection; packaged with its own manifest (data/pseudo/manifest-fr.json) and provenance",
        "semicore": library::SEMICORE_COLLECTION,
        "semicore_elements": library::SEMICORE_SYMBOLS,
        "request": "cell.plane_wave.pseudopotentials = [{element, set}] with set \"standard\", \"semicore\" or \"refit\"; every element not named takes the standard set; written back in atomic-number order without standard entries, and only when one remains (a job choosing nothing keeps its identity); an element absent from the cell or outside the chosen set is refused; refused with cell.spin_orbit (no fully relativistic variant); the calibrated pseudopotential budget term covers the standard set only and is named as omitted otherwise",
        "engine_call": "qemicore_pw::scf::Settings::pseudopotentials (qemicore_pw::species::Pseudopotentials), read by every plane-wave cycle of the job",
        "semicore_use": "selected per element by cell.plane_wave.pseudopotentials (library: qemicore_pw::species::Species::bundled_semicore); the n = 2 shell in valence, generated from PseudoDojo v0.4 inputs with ONCVPSP 3.3.1; packaged with its own manifest (data/pseudo/manifest-semicore.json) and provenance",
        "refit": library::REFIT_COLLECTION,
        "refit_elements": library::REFIT_SYMBOLS,
        "refit_use": "selected per element by cell.plane_wave.pseudopotentials (library: qemicore_pw::species::Species::bundled_refit); the standard PseudoDojo v0.4 input with only the Teter model-core parameters refitted to the semicore equation of state, generated with ONCVPSP 3.3.1; same cutoff and bands as the standard set; packaged with its own manifest (data/pseudo/manifest-refit.json) and provenance"
    });
    document["noncollinear"] = json!({
        "request": "cell.spin = \"noncollinear\" with optional cell.moments = [[x, y, z] per atom, Bohr magnetons] (all zero when absent) and cell.spin_orbit = true|false (false when absent; written back)",
        "engine_call": "qemicore_pw::noncollinear::run: spinor bands on the full mesh, the magnetisation vector mixed with the density; gradient: qemicore_pw::forces::run_noncollinear and stress::run_noncollinear; optimize: the cell relaxation driver with noncollinear::run cold at every trial on the reference lattice's plane waves (scf::Settings::reference_lattice); bands: qemicore_pw::bands::run_noncollinear along cell.bands",
        "spin_orbit": "the j-dependent projectors of the bundled fully relativistic PseudoDojo set, loaded automatically; with every starting moment zero the run is held time-reversal invariant",
        "collection": {"spin_orbit": library::FR_COLLECTION, "without": library::COLLECTION},
        "properties": spinor::PROPERTIES,
        "result": "the plane-wave block (one channel of spinor states, one electron each) and plane_wave.noncollinear: magnetisation, its magnitude, the absolute magnetisation, site moments in spheres of at most spinor::SITE_RADIUS Bohr, the quantisation axis, time_reversal_invariant and the collection; the engine's warnings are the result's; forces, stress and relaxation as the collinear job's (result.gradient, plane_wave.forces, plane_wave.stress, plane_wave.relaxation), spinor bands as plane_wave.band_structure with one channel",
        "site_radius_bohr": spinor::SITE_RADIUS,
        "refused": "dos, phonons, DFPT, dielectric, G0W0, downfolding and every other property but energy, gradient, optimize and bands; task.target, hybrids and SCAN, DFT+U, space-group reduction of the mesh and a relaxation holding the structure's symmetry, slabs, cell.budget and a polarised collinear spin block; cell.moments and cell.spin_orbit without cell.spin"
    });
    document["dfpt"] = json!({
        "requests": {
            "dielectric": "task.prop = \"dielectric\" with cell.dielectric.method = \"dfpt\" (no mesh, bands or cutoff_ha): plane_wave.dfpt instead of the RPA tensor",
            "phonons": "task.prop = \"phonons\" with cell.phonons.born = \"dfpt\" and nac_directions (born_charges and epsilon_infinity refused beside it): the charges and ε∞ of the non-analytic term from the field response of the primitive cell's ground state, recorded as plane_wave.dfpt"
        },
        "theory": dfpt::THEORY,
        "engine_call": "qemicore_pw::dfpt::run with the electric field only, at Γ, default settings",
        "result": "plane_wave.dfpt: ε∞ and its principal values, the Born charges per atom, the charge sum rule's defect (nothing imposed), the direct gap, the ground-state residual, every perturbation's convergence and the omitted list",
        "convergence": "not measured in the k mesh or the cutoff; the dielectric request carries the warning DIELECTRIC_NOT_CONVERGED",
        "refused": "slabs, spin-polarised and non-collinear ground states, DFT+U, hybrids and SCAN, smeared occupations (metals), space-group reduced meshes; q ≠ Γ and strain responses are not offered"
    });
    document["qdet"] = defect::capabilities();
    let environment = solvation::capabilities();
    document["solvation"] = environment["solvation"].clone();
    document["fixed_potential"] = environment["fixed_potential"].clone();
    document["gw"] = json!({
        "track": "research",
        "request": "task.prop = \"gw\" on a plane-wave cell with cell.gw = {bands, cutoff_ha (dielectric, at most the wavefunction cutoff), mesh, kpoints (indices into the full mesh; band edges at each), solution = \"linearised\" | \"iterative\", singularity = \"madelung\" | \"spencer_alavi\"}; bands and cutoff_ha have no default",
        "defaults": {"mesh": "cell.plane_wave.kmesh.divisions", "kpoints": [0], "solution": "linearised", "singularity": "madelung"},
        "engine_call": "qemicore_wannier::gw::run on the semilocal ground state",
        "max_states": qemicore_wannier::gw::MAX_STATES,
        "result": "plane_wave.gw: every quasiparticle with Σx (both kernels), v_xc, Re Σc, Z, the continuation spread and a partial budget; the Kohn-Sham and quasiparticle gaps, the static macroscopic tensor, ξ, the plane waves, the warnings and the omitted list",
        "refused": "spin-orbit coupling and non-collinear states, spin-polarised and smeared ground states (metals), DFT+U, slabs, SCAN and hybrid starts; cell.gw on any other property",
        "bse": {
            "request": "cell.gw.bse = {tda = true, nstates = 5, broadening = 0.005 (Ha), kernel = \"singlet\" | \"triplet\" | \"exchange_only\" | \"independent\", valence (every occupied band), conduction (every empty band of cell.gw.bands)}",
            "engine_call": "qemicore_wannier::bse::run_with on the G0W0 job's own Bloch states, Levels::Quasiparticles of its G0W0 (a two-sided scissor from the computed edges when not every window level was computed)",
            "result": "plane_wave.gw.bse: the lowest q = 0 excitons with their dominant transitions, dipoles and partial budgets, the window's quasiparticle and Kohn-Sham gaps, the binding of the lowest exciton, the absorption onset (5 % of the eps2 maximum) with and without the kernel, the eps2 peak and eps1(0)",
            "max_transitions": qemicore_wannier::bse::MAX_TRANSITIONS,
            "refused": "finite exciton momentum, dynamical screening, a window that splits a degenerate multiplet, more transitions than max_transitions (the engine's, verbatim)",
            "track": "research"
        }
    });
    document["dielectric"] = json!({
            "request": "task.prop = \"dielectric\" with the optional cell.dielectric block: mesh, bands, cutoff_ha, or method = \"dfpt\" (see dfpt)",
            "theory": dielectric::THEORY,
            "engine_calls": "qemicore_wannier::bloch::run, head::run (pseudopotential velocity), polarisation::run, crpa::macroscopic_dielectric",
            "defaults": {
                "mesh": "cell.plane_wave.kmesh.divisions (Γ-centred)",
                "bands_per_filled_band": dielectric::DEFAULT_BAND_FACTOR,
                "cutoff_fraction_of_wavefunction_cutoff": dielectric::DEFAULT_CUTOFF_FRACTION
            },
            "identity": "each member of cell.dielectric enters the run id only when set",
            "multiplets": {
                "rule": "one band above the sum is solved, and a sum whose last band is degenerate with the next at any mesh point is refused, naming the counts that keep the multiplet whole",
                "degeneracy_ha": dielectric::DEGENERACY
            },
            "reported": "plane_wave.dielectric: the tensor with and without local fields, their principal values, the mesh, bands, cutoff and plane waves used",
            "convergence": "not measured; every result carries the warning DIELECTRIC_NOT_CONVERGED",
            "max_mesh_points": qemicore_wannier::bloch::MAX_KPOINTS,
            "max_dielectric_plane_waves": qemicore_wannier::polarisation::MAX_PLANE_WAVES,
            "refused": "a slab, a spin-polarised ground state, DFT+U, a meta-GGA (SCAN) ground state and smearing, from the document; metals, a matrix over the ceiling and a cutoff the grid cannot resolve, by the engine"
    });
    document
}

/// A patch that sets `cell.relax.<member>`, adding the block when the job has
/// none: an `add` below a missing parent would not apply.
fn relax_patch(
    spec: &JobSpec,
    member: &str,
    value: Value,
) -> qemicore_common::schema::remediation::PatchOp {
    use qemicore_common::schema::remediation::PatchOp;
    if spec.cell.as_ref().is_some_and(|c| c.relax.is_some()) {
        PatchOp::add(&format!("/cell/relax/{member}"), value)
    } else {
        PatchOp::add("/cell/relax", json!({ member: value }))
    }
}

/// The way through a refusal or failure of a plane-wave job, or `None` when
/// the job is not one.
#[allow(clippy::too_many_lines)] // One arm per code, each a list of ways through.
pub(crate) fn remediation(
    error: &QError,
    spec: &JobSpec,
) -> Option<Vec<qemicore_common::schema::remediation::Remediation>> {
    use qemicore_common::schema::remediation::{PatchOp, Remediation};
    if let Some(remediations) = super::gaussian::remediation(error, spec) {
        return Some(remediations);
    }
    if spec.cell.is_none() || !requested(spec) {
        // A wavefunction method on a cell: the way through is the engine.
        if let (Some(_), QError::Unsupported { what, .. }) = (&spec.cell, error)
            && what.contains("on a [cell] job")
        {
            return Some(vec![Remediation::patch(
                "UNSUPPORTED",
                vec![
                    PatchOp::replace("/method/method", METHOD),
                    PatchOp::replace("/method/functional", "PBE"),
                ],
                "plane-wave Kohn–Sham DFT, the periodic electronic engine; it also needs cell.plane_wave with a cutoff and a k mesh",
            )
            .closing_with("INVALID_INPUT until cell.plane_wave is given")]);
        }
        return None;
    }
    Some(match error {
        QError::Unsupported { what, .. } if what.starts_with("cutoff ") => vec![
            Remediation::alternative(
                "UNSUPPORTED",
                "raise cell.plane_wave.cutoff_ha to the pseudopotential's low hint named in the refusal",
                "a basis the pseudopotential's source considers usable; the normal and high hints beside it are its converged settings",
            ),
            Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::add("/cell/plane_wave/allow_low_cutoff", true)],
                "the same cutoff accepted with a warning: an unconverged basis, for tests and trends only",
            ),
        ],
        QError::Unsupported { what, .. }
            if what.starts_with("meta-GGA functional SCAN on the bundled pseudopotentials") =>
        {
            vec![
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::add(
                        "/cell/plane_wave/allow_functional_mismatch",
                        true,
                    )],
                    "SCAN on the PBE pseudopotentials, accepted with a warning and an omitted error term: common practice and an uncontrolled approximation",
                )
                .closing_with("success, or UNSUPPORTED naming cell.plane_wave.core_kinetic for a species with a core correction"),
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::replace("/method/functional", "PBE")],
                    "the functional the bundled pseudopotentials were generated with",
                ),
            ]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("hybrid functional")
                && what.contains("on the bundled pseudopotentials") =>
        {
            vec![
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::add(
                        "/cell/plane_wave/allow_functional_mismatch",
                        true,
                    )],
                    "the hybrid on the PBE pseudopotentials, accepted with a warning and the valence-core exchange named as an omitted error term: common practice and an uncontrolled approximation",
                ),
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::replace("/method/functional", "PBE")],
                    "the functional the bundled pseudopotentials were generated with",
                ),
            ]
        }
        QError::Unsupported { what, .. }
            if what.contains("with the hybrid functional") && what.starts_with("task.") =>
        {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/method/functional", "PBE")],
                "the property on the semilocal ground state of the functional the bundled pseudopotentials were generated with",
            )]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("hybrid functional")
                || what.starts_with("meta-GGA functional")
                || what.starts_with("functional ") =>
        {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/method/functional", "PBE")],
                "the functional the bundled pseudopotentials were generated with",
            )]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("task.prop = \"optimize\" with cell.plane_wave.symmetry") =>
        {
            vec![
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![relax_patch(spec, "symmetry", json!("detect"))],
                    "the operations of the starting structure held as constraints, the same ones the engine symmetrises with; fewer free coordinates, and the space group kept to a stated tolerance",
                ),
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::replace(
                        "/cell/plane_wave/symmetry",
                        "time_reversal",
                    )],
                    "the mesh reduced by time reversal alone and nothing symmetrised: more k points, no operations held",
                ),
            ]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("task.prop = \"optimize\" on ")
                && what.ends_with("a cell free to move") =>
        {
            vec![
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![relax_patch(
                        spec,
                        "strain_mask",
                        json!([true, true, true, true, true, true]),
                    )],
                    "the atoms alone relaxed in the held cell, from the forces the engine has for a slab and with a Hubbard U; no stress is evaluated",
                ),
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::replace("/task/prop", "gradient")],
                    "the forces at the given structure, without relaxing it",
                ),
            ]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("task.prop")
                && what.contains("on a non-collinear ground state") =>
        {
            let cell = spec.cell.as_ref();
            let mut collinear = vec![PatchOp::remove("/cell/spin")];
            if cell.is_some_and(|c| c.moments.is_some()) {
                collinear.push(PatchOp::remove("/cell/moments"));
            }
            if cell.is_some_and(|c| c.spin_orbit.is_some()) {
                collinear.push(PatchOp::remove("/cell/spin_orbit"));
            }
            vec![
                Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::replace("/task/prop", "energy")],
                    "the energy and the magnetisation of the spinor ground state",
                ),
                Remediation::patch(
                    "UNSUPPORTED",
                    collinear,
                    "the property on the collinear ground state, without spin-orbit coupling",
                ),
            ]
        }
        QError::Numeric { message, .. } if message.contains("left its symmetry") => {
            vec![Remediation::patch(
                "NUMERIC",
                vec![relax_patch(spec, "symmetry", json!("none"))],
                "the relaxation without the operations: free to lower the symmetry, with every coordinate a variable",
            )]
        }
        QError::Unsupported { what, .. }
            if what.starts_with(&format!("task.prop = \"{}\" on ", dielectric::PROPERTY)) =>
        {
            let block = spec.cell.as_ref().and_then(|c| c.plane_wave.as_ref());
            let mut out = Vec::new();
            if what.contains("a smeared ground state") {
                out.push(Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::remove("/cell/plane_wave/occupations")],
                    "fixed occupations, the default: the occupations of an insulator are zero or one; a metal is then refused by the polarisation, by name",
                ));
            } else if what.contains("a spin-polarised ground state") {
                out.push(Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::remove("/cell/plane_wave/spin")],
                    "the unpolarised ground state, which is the one the polarisation is computed for",
                ));
            } else if what.contains("a Hubbard term") {
                out.push(Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::remove("/cell/plane_wave/hubbard")],
                    "the ground state without DFT+U: the Hubbard term is not carried into the Bloch states",
                ));
            } else if what.contains("SCAN") {
                let mut patch = vec![PatchOp::replace("/method/functional", "PBE")];
                if block.is_some_and(|b| b.allow_functional_mismatch.is_some()) {
                    patch.push(PatchOp::remove(
                        "/cell/plane_wave/allow_functional_mismatch",
                    ));
                }
                if block.is_some_and(|b| b.core_kinetic.is_some()) {
                    patch.push(PatchOp::remove("/cell/plane_wave/core_kinetic"));
                }
                out.push(Remediation::patch(
                    "UNSUPPORTED",
                    patch,
                    "the PBE ground state, the functional of the bundled pseudopotentials; the kinetic-energy-density term of SCAN is not carried into the Bloch states",
                ));
            }
            out.push(Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/task/prop", "energy")],
                "the ground-state energy of the cell, without the dielectric tensor",
            ));
            out
        }
        QError::Unsupported { what, .. }
            if what.starts_with("a dielectric sum of ")
                && what.contains("splits a degenerate multiplet") =>
        {
            vec![Remediation::alternative(
                "UNSUPPORTED",
                "set cell.dielectric.bands to one of the counts the refusal names, so that the multiplet lies wholly outside or inside the sum",
                "a band sum that keeps the crystal's symmetry; more bands cost more and converge the tensor further",
            )]
        }
        QError::Unsupported { what, .. } if what.starts_with("task.prop = ") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/task/prop", "energy")],
                "the ground-state energy of the cell; forces and stress are task.prop = \"gradient\"",
            )]
        }
        QError::Unsupported { what, .. } if what.starts_with("an eigenvalue record") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::add("/cell/plane_wave/eigenvalues", false)],
                "the same job without the per-k eigenvalue record; energies, Fermi level and gap are unchanged",
            )]
        }
        QError::InvalidInput { field, .. } if field == "method.basis" => {
            vec![Remediation::patch(
                "INVALID_INPUT",
                vec![PatchOp::replace("/method/basis", BASIS)],
                "the engine's own name for its basis; the cutoff is cell.plane_wave.cutoff_ha",
            )]
        }
        QError::ScfNoConvergence { .. } => {
            let block = spec.cell.as_ref().and_then(|c| c.plane_wave.as_ref());
            let defaults = scf::Settings::new(Energy::hartree(1.0), [1; 3]);
            let alpha = block
                .and_then(|b| b.mixing)
                .and_then(|m| m.alpha)
                .unwrap_or(defaults.mixing.alpha);
            let cycles = block
                .and_then(|b| b.max_iterations)
                .unwrap_or(defaults.max_iterations);
            let mut out = vec![
                Remediation::patch(
                    "SCF_NO_CONV",
                    vec![PatchOp::add("/cell/plane_wave/mixing/alpha", alpha / 2.0)],
                    "half the linear mixing fraction: slower, and steadier against charge sloshing",
                )
                .closing_with("success, or SCF_NO_CONV if the cycle limit is reached first"),
                Remediation::patch(
                    "SCF_NO_CONV",
                    vec![PatchOp::add(
                        "/cell/plane_wave/max_iterations",
                        cycles.saturating_mul(2),
                    )],
                    "twice the cycle limit, for a cycle that was converging",
                ),
            ];
            let fixed = block
                .and_then(|b| b.occupations)
                .is_none_or(|o| o.kind == qemicore_common::schema::cell::PlaneWaveSmearing::Fixed);
            let polarised_without_moment = block
                .and_then(|b| b.spin)
                .is_some_and(|s| s.polarised && s.fixed_moment.is_none());
            if fixed && !polarised_without_moment {
                out.push(Remediation::patch(
                    "SCF_NO_CONV",
                    vec![PatchOp::add(
                        "/cell/plane_wave/occupations",
                        json!({"kind": "gaussian", "width_ha": 0.01}),
                    )],
                    "Gaussian smearing of 0.01 Ha: a metal, or a small-gap cell on a coarse mesh, does not converge with fixed occupations; the reported energy becomes the free energy",
                ));
            }
            out
        }
        QError::OptNoConvergence { .. } => {
            let cycles = spec
                .cell
                .as_ref()
                .and_then(|c| c.relax.as_ref())
                .and_then(|r| r.max_cycles)
                .map_or(qemicore_opt::cell::MAX_CYCLES, |n| n as usize);
            vec![
                Remediation::patch(
                    "OPT_NO_CONV",
                    vec![PatchOp::add(
                        "/cell/relax/max_cycles",
                        cycles.saturating_mul(2).min(qemicore_opt::cell::CYCLE_CEILING),
                    )],
                    "twice the step limit, for a relaxation that was still descending; the failed result carries the structure it reached",
                )
                .closing_with("success, or OPT_NO_CONV with the longer history"),
            ]
        }
        QError::TargetUnreachable { .. } => {
            let limit = spec.cell.as_ref().and_then(|c| c.ladder).map_or(
                (DEFAULT_MAX_RUNGS, DEFAULT_MAX_RUNGS),
                |l| {
                    (
                        l.max_cutoff_rungs.unwrap_or(DEFAULT_MAX_RUNGS),
                        l.max_mesh_rungs.unwrap_or(DEFAULT_MAX_RUNGS),
                    )
                },
            );
            let mut out = Vec::new();
            if limit.0 < MAX_RUNGS || limit.1 < MAX_RUNGS {
                out.push(
                    Remediation::patch(
                        "TARGET_UNREACHABLE",
                        vec![
                            PatchOp::add("/cell/ladder/max_cutoff_rungs", MAX_RUNGS),
                            PatchOp::add("/cell/ladder/max_mesh_rungs", MAX_RUNGS),
                        ],
                        "the longest ladder the job layer runs; each rung costs more than the one before it",
                    )
                    .closing_with("success, or TARGET_UNREACHABLE with the longer sequence recorded"),
                );
            }
            out.push(Remediation::alternative(
                "TARGET_UNREACHABLE",
                "start the ladder higher: raise cell.plane_wave.cutoff_ha and kmesh to the last rung the failed result records",
                "the same contract from a first rung nearer convergence",
            ));
            out.push(
                Remediation::patch(
                    "TARGET_UNREACHABLE",
                    vec![PatchOp::remove("/task/target"), PatchOp::remove("/cell/ladder")],
                    "the pinned (cutoff, k-mesh) alone, with its convergence error listed as not measured",
                ),
            );
            out
        }
        QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        } => {
            let raise_gib = requested_bytes
                .saturating_sub(*available_bytes)
                .div_ceil(1 << 30)
                .max(1);
            vec![
                Remediation::alternative(
                    "MEM_EXCEEDED",
                    &format!("raise --memory-gib by at least {raise_gib}"),
                    "a ceiling the plane-wave arrays fit under, if the machine has it",
                ),
                Remediation::patch(
                    "MEM_EXCEEDED",
                    vec![PatchOp::add("/cell/plane_wave/symmetry", "space_group")],
                    "the mesh reduced by the space group: fewer k points hold wavefunctions; the density, forces and stress are symmetrised",
                )
                .closing_with("success, or MEM_EXCEEDED if the irreducible mesh does not fit either"),
            ]
        }
        _ => Vec::new(),
    })
}
