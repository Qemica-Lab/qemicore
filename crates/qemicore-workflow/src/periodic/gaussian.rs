//! Gaussian periodic jobs on a cell: the job layer of `qemicore-gbloch`, the
//! second periodic engine.
//!
//! # How a job names the engine
//!
//! `method.method = "GTO-HF"`, `"GTO-DFT"` or `"GTO-MP2"`, with a `[cell]`
//! block, `cell.gaussian`, and the structure as CIF or POSCAR in `mol.geom`.
//! The names read beside `"PW-DFT"`: the basis family, then the method. A
//! Kohn–Sham job names its functional the way a molecular one does
//! (`method.functional`), and `method.basis` is what it says — the Gaussian
//! orbital basis, all-electron, expanded in Bloch sums. The selector is
//! explicit: a `[cell]` job with any molecular method name is still refused,
//! so no request reaches the Gaussian engine by accident.
//!
//! # One door
//!
//! `validate_request` is called first by every entry point (through the
//! plane-wave door, which every entry point calls before anything else), so a
//! request is refused in the same words by `execute`, `plan` and
//! `settings::canonical_spec`, before a run id exists. It refuses by name: a
//! charged cell, `mol.mult` (a cell's spin is `cell.gaussian.spin`), smearing
//! or spin on `GTO-MP2`, a slab, wire or isolated cell, a functional
//! other than LDA, PBE, PBE0 and B3LYP (a meta-GGA, a range-separated hybrid
//! and a functional with nonlocal correlation in the engine's own words), an
//! element beyond krypton in a Kohn–Sham job, every property but the energy
//! and, on `GTO-HF` and `GTO-DFT`, the finite-difference gradient (no stress,
//! optimizer or Hessian), a gradient whose convergence is not stated at or
//! below `forces::MAX_CONVERGENCE`, `task.target` (no measured ladder
//! exists for this engine), a correlation-fitting auxiliary set, every
//! molecular control, and every block of another periodic method. A job that
//! names no Gaussian method and carries no `cell.gaussian` passes untouched.
//! What only the engine can find — a metal under fixed occupations (the gap
//! floor), a basis whose overlap is linearly dependent beyond projection — is
//! a failed result.
//!
//! # Occupations and spin
//!
//! `cell.gaussian.occupations = {kind, width_ha, order}` sets the engine's
//! `Settings::occupations`: fixed (the default), Fermi–Dirac, Gaussian,
//! Methfessel–Paxton of a stated order or cold smearing; an odd electron
//! count is then accepted, and the cell is built with `Cell::open`.
//! `cell.gaussian.spin = {unpaired, fixed_moment}` runs the unrestricted
//! cycles (`uhf::attempt_from`, `uks::attempt_from`) at that moment, held by
//! default, from the core start or, with `cell.gaussian.initial_moments`
//! (one per atom, summing to `unpaired`), from a start with those site
//! moments: the broken-symmetry start of an antiferromagnet. The result
//! reports the Mulliken site moments the state converged to, and with fixed
//! occupations the spin contamination and `⟨S²⟩`. Each is written into the
//! canonical document only when given (fixed occupations are written as
//! absent), so every restricted job with fixed occupations keeps its
//! identity.
//!
//! # Forces
//!
//! `task.prop = "gradient"` on `GTO-HF` or `GTO-DFT` runs
//! `qemicore_gbloch::forces::run` after the job's own state: finite
//! differences of converged energies (the free energy under smearing), with
//! `cell.gaussian.forces = {step_bohr, richardson}` resolved to the engine's
//! defaults and written into the identity. The job must state
//! `cell.gaussian.convergence` at or below `forces::MAX_CONVERGENCE`; the
//! engine's looser default is refused rather than tightened. The result
//! carries `gaussian_bloch.forces` — the forces, each component's error
//! estimate under Richardson extrapolation, the net force — labelled
//! finite-difference, and `gradient` (`−F`, method `finite-difference`).
//! Stress is refused by name.
//!
//! # The auxiliary basis
//!
//! One set fits every Coulomb integral of the cell: the Hartree and exchange
//! terms of the mean field, and the correlation integrals of MP2, which read
//! the same tensors. It must be a set fitted for Coulomb and exchange; a
//! correlation-fitting (RI) set would fit the mean field badly and is
//! refused. The MP2 energy is therefore the density-fitted MP2 energy for
//! the JK set, and every MP2 result says so — unless
//! `cell.gaussian.mp2.auxiliary` names a correlation-fitting set, which is
//! fitted a second time over the same cell and mesh and read by the
//! correlation integrals alone.
//!
//! # The options of MP2
//!
//! `cell.gaussian.mp2 = {variant, kappa, sigma, frozen_core, auxiliary}`, on
//! `GTO-MP2` only. `variant` is `"MP2"` (the default) or one of the molecular
//! variants' names — `"SCS-MP2"`, `"SOS-MP2"`, `"kappa-MP2"`, `"sigma2-MP2"`
//! — with the coefficients and the default strengths of
//! `qemicore_corr::mp2::variant`; `frozen_core` is a count of bands per cell,
//! `"conventional"` (the molecular table summed over the atoms of the cell)
//! or `"none"`. The library call is `qemicore_gbloch::mp2::run_with`; the
//! spin-component coefficients are applied here, to the two components it
//! returns. Every MP2 result itemises the same- and opposite-spin
//! components. Absent, the job is the job it was: `mp2::run_with` at its
//! defaults is `mp2::run` to the bit, and the block is written into the
//! canonical document only when it asks for something.
//!
//! # A fragment correction
//!
//! `cell.gaussian.fragment_correction = {fragments, solver, bath_threshold,
//! bno_threshold}`, on `GTO-MP2` only, folds the converged state to the
//! Born–von Kármán supercell of the mesh
//! (`qemicore_embed::periodic_sie::fold`), solves the fragments of the
//! primitive cell with CCSD(T) or CCSD and with MP2 in the same clusters
//! (`periodic_sie::run`) and adds the difference to the k-point MP2 energy
//! (`periodic_sie::composite`). `energy` of the result is the composite;
//! `gaussian_bloch.fragment_correction` itemises every term. Toy scale: the
//! supercell's integrals are dense and the bridge stops at
//! `periodic_sie::MAX_FUNCTIONS` functions, refused before anything runs.
//! Refused by name: every other method, every option of
//! `cell.gaussian.mp2`, the lean pair storage, the range-separated fit, a
//! two-mesh extrapolation, and fragments that are not the atoms of the
//! primitive cell, each once.
//!
//! # Two meshes
//!
//! `cell.gaussian.finite_size = {coarse_kmesh}` runs the job's energy on
//! that mesh first and on `cell.gaussian.kmesh` second, and extrapolates the
//! self-consistent and the correlation energy separately, linearly in
//! `1/N_k` (`qemicore_gbloch::finite_size::run`). `energy` of the
//! result is the extrapolated one; `gaussian_bloch.finite_size` itemises
//! both runs, the two steps and their summed magnitude, which enters the
//! budget as a heuristic term in place of the "finite k-mesh: not estimated"
//! omission. The rest of the block describes the finer mesh. Refused by
//! name: a functional without exact exchange (its mesh error is not a power
//! law), smearing, a gradient, and two meshes that are not the same
//! multiple of one another along every axis.
//!
//! # Identity
//!
//! The canonical document writes `cell.gaussian` whole: the mesh, the
//! auxiliary set, the range-separation exponent, the four lattice and fit
//! thresholds, the linear-dependence threshold, the convergence controls, the
//! quadrature of a Kohn–Sham job and whether eigenvalues are recorded, each at
//! the engine's default unless given. The block is absent from every other
//! job, whose identity is unchanged.
//!
//! # What the result carries
//!
//! `energy.total` is the energy **per unit cell**. The `gaussian_bloch` block
//! holds the decomposition, the gap over the sampled k-points, the k-points
//! with their weights and (size-bounded) band energies, the directions the
//! overlap dropped and the auxiliary functions the fit kept, and the two
//! Coulomb-accuracy figures, each labelled for what it is: the rigorous bound
//! on the Ewald truncation of the nuclear energy, and the estimate of the
//! electronic lattice-sum truncations. A Kohn–Sham result adds the
//! quadrature, and the measured quadrature term when a reference grid was
//! asked for; an MP2 result adds the correlation energy. A smeared result
//! reports the free energy `F = E − σS` as `energy.total`, as the plane-wave
//! route does, with the Fermi levels, the entropy, `F`, the zero-width
//! estimate and the (size-bounded) occupations in `gaussian_bloch.smearing`;
//! an unrestricted one carries both channels' band energies, gaps and the
//! moment in `gaussian_bloch.spin`.

use std::time::Instant;

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        job::JobSpec,
        plan::{BasisNeed, CostEstimate, MemoryNeed, PlanDocument},
        result::{CalcResult, Energies, PlanInfo, Status},
        version::PLAN_SCHEMA,
    },
};
use qemicore_corr::mp2::Mp2Variant;
use qemicore_gbloch::{
    Cell, KPoints, Occupations, Settings, cell as gcell, fitting, grid, mp2, occupations, overlap,
    rhf, rks::KsSettings, uhf, uks, xc,
};
use qemicore_pbc::Crystal;
use serde_json::{Value, json};

use super::{formula, load};
use crate::execute::Exports;

mod report;
mod resolve;

pub(crate) use resolve::Resolved;

/// The method names that select the Gaussian periodic engine.
pub const METHODS: [&str; 3] = ["GTO-HF", "GTO-DFT", "GTO-MP2"];
/// Engine name recorded in a result's run block.
pub const ENGINE: &str = "native-gaussian-bloch";
/// Functionals the engine is validated for, as `method.functional` names them.
pub const FUNCTIONALS: &[&str] = &["LDA", "PBE", "PBE0", "B3LYP"];
/// Every `task.prop` of a Gaussian periodic job.
pub const PROPERTIES: &[&str] = &["energy", "gradient"];
/// Largest band-energy record of a result: k-points × bands. A larger one
/// is refused before the run unless `cell.gaussian.eigenvalues = false`
/// omits it.
pub const MAX_EIGENVALUES: usize = super::plane_wave::MAX_EIGENVALUES;
/// Highest atomic number of a Kohn–Sham job: the reviewed atomic-grid data
/// of the cell quadrature stop at krypton (the molecular grid's reach to
/// radon serves valence ECP atoms, which no cell carries).
pub const MAX_KS_ELEMENT: u32 = *qemicore_gbloch::grid::REVIEWED_ELEMENTS.end();
/// Bytes a plan adds for the engine's small reservations that no array count
/// above covers — the Ewald sums of the nuclei and of the Madelung constant,
/// the structure's own admission — each charged at a mebibyte or more. An
/// allowance, stated as one.
pub const SCRATCH_ALLOWANCE_BYTES: u64 = 4 << 20;
/// Warning raised when the overlap of the Bloch basis lost directions.
pub const LINEAR_DEPENDENCE_WARNING: &str = "GBLOCH_LINEAR_DEPENDENCE";
/// Warning raised when the Coulomb metric discarded auxiliary functions.
pub const FIT_WARNING: &str = "GBLOCH_FIT_DISCARDED";

/// Which Gaussian periodic method a job names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    /// Restricted Hartree–Fock.
    Hf,
    /// Restricted Kohn–Sham, with a global hybrid's exact exchange.
    Ks,
    /// Hartree–Fock and the second-order correlation energy.
    Mp2,
}

impl Level {
    /// The level a method name spells, case-insensitively.
    fn parse(method: &str) -> Option<Self> {
        [Self::Hf, Self::Ks, Self::Mp2]
            .into_iter()
            .find(|level| method.eq_ignore_ascii_case(level.label()))
    }

    /// The canonical spelling.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Hf => METHODS[0],
            Self::Ks => METHODS[1],
            Self::Mp2 => METHODS[2],
        }
    }
}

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

/// The Gaussian method a job names, if it names one.
fn level(spec: &JobSpec) -> Option<Level> {
    Level::parse(&spec.method.method)
}

/// Whether the job names the Gaussian periodic engine.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    level(spec).is_some()
}

/// The Gaussian door: refuse, by name and before anything runs, every
/// request naming the Gaussian periodic engine that it cannot answer, and
/// `cell.gaussian` on any other job. Every other job passes untouched.
///
/// # Errors
/// `UNSUPPORTED` or `INVALID_INPUT`, naming the engine and the member.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(level) = level(spec) else {
        if spec.cell.as_ref().is_some_and(|c| c.gaussian.is_some()) {
            return Err(invalid(
                "cell.gaussian",
                &format!(
                    "read only by the Gaussian periodic methods ({}); a {} job would accept and discard it",
                    METHODS.join(", "),
                    spec.method.method.to_ascii_uppercase()
                ),
            ));
        }
        return Ok(());
    };
    let resolved = resolve::resolve(spec, level)?;
    // The structure is parsed under a context of its own: the door has none,
    // and the text is bounded by the source checks the resolution made.
    let ctx = Ctx::new();
    let (crystal, _) = load(&ctx, &resolved.spec)?;
    structure(&ctx, &crystal, &resolved).map(|_| ())
}

/// The identity-bearing document of a Gaussian periodic job.
///
/// # Errors
/// As [`validate_request`].
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    let level = level(spec).ok_or_else(|| QError::Internal {
        location: "periodic::gaussian::canonical".into(),
        message: "a job that names no Gaussian method reached the Gaussian engine".into(),
    })?;
    resolve::resolve(spec, level).map(|resolved| resolved.spec)
}

fn resolved(spec: &JobSpec) -> Result<Resolved> {
    let level = level(spec).ok_or_else(|| QError::Internal {
        location: "periodic::gaussian".into(),
        message: "a job that names no Gaussian method reached the Gaussian engine".into(),
    })?;
    resolve::resolve(spec, level)
}

/// What the structure fixes, before any integral.
struct Atoms {
    sites: usize,
    functions: usize,
    auxiliary_functions: usize,
    kpoints: usize,
    occupied: usize,
    /// An upper bound on the reciprocal vectors the fit sums for one
    /// momentum transfer.
    reciprocal_points: usize,
    /// Bands per cell a `GTO-MP2` job leaves out of the correlation.
    frozen: usize,
    /// Functions per cell of the correlation-fitting set of a second fit.
    correlation_auxiliary_functions: Option<usize>,
    /// Tensors the mean field's fit keeps, and tensors a fit of every pair
    /// keeps (the second fit of a `GTO-MP2` job), with the job's storage.
    stored_pairs: [usize; 2],
}

/// The k-pairs the engine's own entry point fits for a job: `rks::attempt`
/// and `uks::attempt` ask `Pairs::for_exchange` of the functional they solve
/// for; Hartree–Fock and MP2 read every pair.
pub(crate) fn fit_pairs(resolved: &Resolved) -> fitting::Pairs {
    match (resolved.level, resolved.functional.as_ref()) {
        (Level::Ks, Some(functional)) => fitting::Pairs::for_exchange(functional.exact_exchange()),
        _ => fitting::Pairs::All,
    }
}

/// The bands per cell a `GTO-MP2` job freezes: the count given, or the
/// molecular convention summed over the atoms of the cell.
fn frozen_bands(cell: &Cell<'_>, frozen: resolve::Frozen, occupied: usize) -> Result<usize> {
    let count = match frozen {
        resolve::Frozen::Count(count) => count,
        resolve::Frozen::Conventional => {
            let mut count = 0_usize;
            for atom in cell.atoms() {
                count += qemicore_corr::mp2::conventional_frozen_core(atom.z)?;
            }
            count
        }
    };
    if count > 0 && count >= occupied {
        return Err(invalid(
            "cell.gaussian.mp2.frozen_core",
            &format!(
                "{count} frozen bands leave none of the {occupied} occupied bands per cell to correlate"
            ),
        ));
    }
    Ok(count)
}

/// Reciprocal lattice vectors `G` with `|G| ≤ radius`, counted: an upper
/// bound on the vectors `p = q + G` with `|p|` within the fit's cutoff for
/// every transfer `q`, when `radius` is the cutoff plus the longest `|q|`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "index bounds of a lattice sum that the engine itself limits to a million images"
)]
fn reciprocal_count(cell: &Cell<'_>, radius: f64) -> usize {
    let b = cell.reciprocal();
    let a = cell.vectors();
    let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let bound = |i: usize| {
        (radius * norm(a[i]) / std::f64::consts::TAU)
            .ceil()
            .min(1e6) as i64
    };
    let (n0, n1, n2) = (bound(0), bound(1), bound(2));
    let mut count = 0_usize;
    for i in -n0..=n0 {
        for j in -n1..=n1 {
            for k in -n2..=n2 {
                let n = [i as f64, j as f64, k as f64];
                let g = [0, 1, 2].map(|c| n[0] * b[0][c] + n[1] * b[1][c] + n[2] * b[2][c]);
                if norm(g) <= radius {
                    count += 1;
                }
            }
        }
    }
    count
}

/// The refusals that follow from the structure and need no integral: the
/// engine's own refusals of the cell and the mesh, in its words; an element
/// beyond krypton in a Kohn–Sham job; an MP2 job with no empty band; and a
/// band-energy record above [`MAX_EIGENVALUES`].
fn geometry(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Atoms> {
    if resolved.level == Level::Ks {
        for site in crystal.sites() {
            if site.z > MAX_KS_ELEMENT {
                return Err(unsupported(
                    &format!(
                        "element {} in a GTO-DFT cell job: the cell quadrature's reviewed atomic-grid data cover H to Kr",
                        qemicore_mol::element::symbol(site.z)?
                    ),
                    "use GTO-HF or GTO-MP2, whose integrals need no quadrature, or a cell of lighter elements",
                ));
            }
        }
    }
    let cell = build_cell(ctx, crystal, resolved)?;
    let kpoints = KPoints::new(ctx, &cell, resolved.mesh)?;
    let functions = cell.basis().n_functions();
    let occupied = cell.electrons() / 2;
    if let Some(spin) = resolved.spin {
        admit_spin(spin, cell.electrons(), resolved.settings.occupations)?;
        if let Some(moments) = resolved.initial_moments.as_deref() {
            admit_moments(&cell, spin, moments)?;
        }
    }
    if resolved.forces.is_some() && cell.atoms().len() > qemicore_gbloch::forces::MAX_ATOMS {
        return Err(unsupported(
            &format!(
                "finite-difference forces on {} atoms per cell (task.prop = \"gradient\")",
                cell.atoms().len()
            ),
            &format!(
                "the driver makes six or twelve complete calculations per atom and stops at {} atoms; ask for the energy",
                qemicore_gbloch::forces::MAX_ATOMS
            ),
        ));
    }
    if resolved.level == Level::Mp2 && functions <= occupied {
        return Err(unsupported(
            &format!(
                "GTO-MP2 in {} with {functions} functions per cell and {occupied} occupied bands: no empty band to correlate",
                resolved.basis
            ),
            "use a basis with virtual functions",
        ));
    }
    // Both channels of an unrestricted state, and the occupations beside
    // the band energies under smearing.
    let channels = if resolved.spin.is_some() { 2 } else { 1 };
    let copies = if resolved.settings.occupations == Occupations::Fixed {
        1
    } else {
        2
    };
    let record = kpoints
        .len()
        .saturating_mul(functions)
        .saturating_mul(channels * copies);
    if resolved.eigenvalues && record > MAX_EIGENVALUES {
        return Err(unsupported(
            &format!(
                "a band-energy record of {record} values ({} k-points × {functions} bands × {channels} spin channel(s){}) in a Gaussian periodic result",
                kpoints.len(),
                if copies == 2 {
                    ", with the occupations"
                } else {
                    ""
                }
            ),
            &format!(
                "the result carries at most {MAX_EIGENVALUES}; set cell.gaussian.eigenvalues = false to omit the record, which is never truncated"
            ),
        ));
    }
    let longest = kpoints
        .transfers()
        .iter()
        .map(|q| (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt())
        .fold(0.0_f64, f64::max);
    let frozen = frozen_bands(&cell, resolved.mp2.frozen, occupied)?;
    // The second cell is built for its size and for the engine's own
    // refusals of the set, in its words.
    let correlation_auxiliary_functions = resolved
        .mp2
        .auxiliary
        .map(|set| {
            Cell::new(ctx, crystal, 0, resolved.basis, set)
                .map(|cell| cell.auxiliary().n_functions())
        })
        .transpose()?;
    let storage = resolved.settings.pair_storage;
    let stored_pairs = [
        fitting::stored_pairs(&kpoints, fit_pairs(resolved), storage)?,
        fitting::stored_pairs(&kpoints, fitting::Pairs::All, storage)?,
    ];
    Ok(Atoms {
        frozen,
        correlation_auxiliary_functions,
        stored_pairs,
        sites: cell.atoms().len(),
        functions,
        auxiliary_functions: cell.auxiliary().n_functions(),
        kpoints: kpoints.len(),
        occupied,
        reciprocal_points: reciprocal_count(&cell, resolved.settings.reciprocal_cutoff() + longest),
    })
}

/// [`geometry`], and what the structure decides of a fragment correction
/// when the job asks for one: what the door and the admission both read.
fn structure(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Atoms> {
    let atoms = geometry(ctx, crystal, resolved)?;
    if let Some(fragment) = resolved.fragment.as_ref() {
        admit_fragments(fragment, atoms.sites, atoms.functions, atoms.kpoints)?;
    }
    Ok(atoms)
}

/// What the structure decides of a fragment correction: a supercell the
/// bridge holds dense, and fragments that are the atoms of the primitive
/// cell, each once — the correction of one cell and of nothing else.
fn admit_fragments(
    fragment: &resolve::FragmentControls,
    sites: usize,
    functions: usize,
    kpoints: usize,
) -> Result<()> {
    use qemicore_embed::periodic_sie::MAX_FUNCTIONS;
    let field = resolve::FRAGMENT_FIELD;
    let supercell = functions.saturating_mul(kpoints);
    if supercell > MAX_FUNCTIONS {
        return Err(invalid(
            field,
            &format!(
                "the supercell the mesh folds to has {supercell} basis functions ({functions} \
                 per cell on {kpoints} k-points) and the bridge holds its two-electron integrals \
                 dense, up to {MAX_FUNCTIONS} functions: a toy-scale route. Use a smaller mesh \
                 or basis, or drop the correction"
            ),
        ));
    }
    let mut held = vec![false; sites];
    for (index, atoms) in fragment.fragments.iter().enumerate() {
        for &atom in atoms {
            let Some(slot) = held.get_mut(atom) else {
                return Err(invalid(
                    &format!("{field}.fragments[{index}]"),
                    &format!(
                        "atom {} is outside the primitive cell, which holds {sites} atoms: a \
                         fragment is made of atoms of the cell as given (cell 0 of the \
                         supercell), and by translation they stand for every cell",
                        atom + 1
                    ),
                ));
            };
            *slot = true;
        }
    }
    if let Some(missing) = held.iter().position(|held| !held) {
        return Err(invalid(
            &format!("{field}.fragments"),
            &format!(
                "atom {} of the primitive cell is in no fragment: the composite is an energy \
                 per cell, so the fragments must hold every atom of the cell once",
                missing + 1
            ),
        ));
    }
    Ok(())
}

/// Bytes a fragment correction adds: the folded supercell (its dense
/// integrals and four matrices) and the bridge's own workspace
/// (`periodic_sie::workspace_bytes`). The cluster solvers admit their own
/// storage on top when they run.
fn fragment_bytes(functions: usize, kpoints: usize) -> Result<u64> {
    let n = functions.saturating_mul(kpoints) as u64;
    let folded = n
        .checked_pow(4)
        .and_then(|x| x.checked_add(n.checked_mul(n)?.checked_mul(4)?))
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| {
            unsupported(
                "a Gaussian periodic job beyond the addressable range",
                "reduce the k-mesh, the basis or the cell",
            )
        })?;
    Ok(
        folded.saturating_add(qemicore_embed::periodic_sie::workspace_bytes(
            functions.saturating_mul(kpoints),
        )?),
    )
}

/// The cell a job runs on: [`Cell::open`] when the electron count may be
/// odd — an unrestricted job or smeared occupations — and [`Cell::new`],
/// which refuses an odd count, otherwise.
fn build_cell<'a>(ctx: &Ctx, crystal: &'a Crystal, resolved: &Resolved) -> Result<Cell<'a>> {
    if resolved.open() {
        Cell::open(ctx, crystal, 0, resolved.basis, resolved.auxiliary)
    } else {
        Cell::new(ctx, crystal, 0, resolved.basis, resolved.auxiliary)
    }
}

/// The spin refusals the engine makes from the electron count before any
/// integral, made here so that the plan makes them too, in the job's names.
fn admit_spin(spin: uhf::Spin, electrons: usize, scheme: Occupations) -> Result<()> {
    let unpaired = spin.unpaired as usize;
    if unpaired > electrons || !(electrons - unpaired).is_multiple_of(2) {
        return Err(invalid(
            "cell.gaussian.spin.unpaired",
            &format!(
                "{unpaired} unpaired electrons are not possible with {electrons} electrons per cell: N_alpha - N_beta must have the parity of the electron count and not exceed it"
            ),
        ));
    }
    if spin.fixed_moment && scheme != Occupations::Fixed && unpaired == electrons {
        return Err(unsupported(
            "a fixed moment that leaves the beta channel empty, with smearing (cell.gaussian.spin)",
            "an empty channel has no Fermi level: use fixed occupations, which hold it empty exactly",
        ));
    }
    Ok(())
}

/// The site-moment refusals the engine makes before any integral, made here
/// so that the plan makes them too, in the job's names.
fn admit_moments(cell: &Cell<'_>, spin: uhf::Spin, moments: &[f64]) -> Result<()> {
    let field = "cell.gaussian.initial_moments";
    let atoms = cell.atoms();
    if moments.len() != atoms.len() {
        return Err(invalid(
            field,
            &format!(
                "{} moments for {} atoms per cell: give one per atom, in the structure's order",
                moments.len(),
                atoms.len()
            ),
        ));
    }
    for (index, (&m, atom)) in moments.iter().zip(atoms).enumerate() {
        if m.abs() > f64::from(atom.z) {
            return Err(invalid(
                field,
                &format!(
                    "the moment {m} of atom {index} exceeds its nuclear charge {}",
                    atom.z
                ),
            ));
        }
    }
    let sum: f64 = moments.iter().sum();
    if (sum - f64::from(spin.unpaired)).abs() > 1e-9 {
        return Err(invalid(
            field,
            &format!(
                "the moments sum to {sum}, not to cell.gaussian.spin.unpaired = {}",
                spin.unpaired
            ),
        ));
    }
    Ok(())
}

/// What a job needs, sized from the structure before anything is computed.
struct Need {
    atoms: Atoms,
    /// The formal bytes of the fitted tensors.
    fitted_bytes: u64,
    /// The k-pairs the fit holds: every pair wherever exact exchange is
    /// read (Hartree–Fock, a hybrid, MP2), the diagonal ones for a pure
    /// functional.
    pairs: fitting::Pairs,
    /// An upper bound on the points of each quadrature: the cycle's, and the
    /// reference grid's.
    grid_points: [u64; 2],
    /// Bytes of the arrays the estimate counts.
    required_bytes: u64,
}

/// Bytes a `GTO-MP2` job adds to its mean field: the transformed tensors at
/// the rank of the fit the correlation integrals read, over the bands that
/// are correlated; and, for a second fit over a correlation-fitting set, its
/// tensors (twice, as the first fit's are counted) and its workspace of
/// reciprocal weights and metrics. `None` beyond the addressable range.
fn correlation_bytes(atoms: &Atoms) -> Option<u64> {
    let (nk, nbf) = (atoms.kpoints as u64, atoms.functions as u64);
    let fit = atoms.correlation_auxiliary_functions;
    let transformed = [
        32_u64,
        nk,
        nk,
        fit.unwrap_or(atoms.auxiliary_functions) as u64,
        atoms.occupied.saturating_sub(atoms.frozen) as u64,
        atoms.functions.saturating_sub(atoms.occupied) as u64,
    ]
    .iter()
    .try_fold(1_u64, |acc, &n| acc.checked_mul(n))?;
    let Some(set) = fit.map(|set| set as u64) else {
        return Some(transformed);
    };
    // `fitting::formal_bytes_for(Pairs::All, ..)`, twice: `N_k²` tensors
    // with the default storage, the kept ones with the lean one.
    let tensors = [32_u64, atoms.stored_pairs[1] as u64, set + 1, nbf, nbf]
        .iter()
        .try_fold(1_u64, |acc, &n| acc.checked_mul(n))?;
    let work = 16_u64
        .saturating_mul(nk)
        .saturating_mul(set + 1)
        .saturating_mul(atoms.reciprocal_points as u64)
        .saturating_add(
            32_u64
                .saturating_mul(nk)
                .saturating_mul(set)
                .saturating_mul(set),
        );
    Some(transformed.saturating_add(tensors).saturating_add(work))
}

/// Size the job, refuse what the memory budget cannot hold, and return the
/// sizes.
///
/// The byte count is the engine's own: twice
/// [`fitting::formal_bytes_for`] of the k-pairs the job's fit holds (the
/// unfitted rows and the fitted tensors are alive together at the end of the
/// fit) — every pair, `N_k²` of them, for Hartree–Fock, a hybrid and MP2,
/// and the `N_k` diagonal ones for a pure functional, whose cycle reads no
/// other ([`fitting::Pairs::for_exchange`]) — and the fit's workspace of
/// reciprocal weights and metrics, at an upper bound on the reciprocal
/// vectors of one transfer (every `G` within the cutoff plus the longest
/// transfer), the one-electron matrices, the
/// table of Bloch-function values of each quadrature
/// ([`xc::table_bytes`]) at an upper bound on its points — atoms × radial
/// shells × points of the full angular rule, before pruning and the
/// partition remove any — when the ceiling holds the job with them, and one
/// batch of those values ([`xc::DIRECT_BYTES`]) when it does not, since the
/// engine then recomputes them at every evaluation instead of refusing — and
/// the transformed MP2 tensors at the full
/// auxiliary rank, with [`SCRATCH_ALLOWANCE_BYTES`] for the engine's small
/// reservations. An admission estimate, not a forecast of resident memory.
fn admission(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Need> {
    ctx.check_cancelled()?;
    let atoms = structure(ctx, crystal, resolved)?;
    let (nk, naux, nbf) = (atoms.kpoints, atoms.auxiliary_functions, atoms.functions);
    // The pairs the engine's own entry point fits for this job: `rks::attempt`
    // and `uks::attempt` ask `Pairs::for_exchange` of the functional they
    // solve for; Hartree–Fock and MP2 read every pair.
    let pairs = fit_pairs(resolved);
    // With the default storage the count below is `pairs.count(nk)` and the
    // figure `fitting::formal_bytes_for`; with the lean storage it is
    // `fitting::stored_bytes`, the tensors the fit keeps.
    let fitted_bytes = match resolved.settings.pair_storage {
        qemicore_gbloch::PairStorage::Every => fitting::formal_bytes_for(pairs, nk, naux, nbf)?,
        qemicore_gbloch::PairStorage::Unique => [atoms.stored_pairs[0], naux + 1, nbf, nbf]
            .iter()
            .try_fold(16_u64, |acc, &n| acc.checked_mul(n as u64))
            .ok_or_else(|| {
                unsupported(
                    "a Gaussian periodic job beyond the addressable range",
                    "reduce the k-mesh, the basis or the cell",
                )
            })?,
    };
    // The fit's own workspace beside its tensors: the reciprocal weights and
    // the metrics, as the engine counts them (`fitting::work_bytes_for`), at
    // an upper bound on the reciprocal vectors of one transfer. The weights
    // are held for the transfers the pairs carry — all `N_k` of them, or the
    // zero transfer alone for the diagonal pairs; the metrics for every one.
    let np = atoms.reciprocal_points as u64;
    let transfers = match pairs {
        fitting::Pairs::All => nk as u64,
        fitting::Pairs::Diagonal => (nk as u64).min(1),
    };
    // The range-separated fit holds a second set of reciprocal weights; its
    // longer reciprocal sum is already in the count of vectors, which
    // follows the cutoff of the scheme (`Settings::reciprocal_cutoff`).
    let weight_sets = match resolved.settings.fit {
        qemicore_gbloch::FitScheme::Compensated => 1_u64,
        qemicore_gbloch::FitScheme::RangeSeparated { .. } => 2,
    };
    let fit_work = 16_u64
        .saturating_mul(weight_sets)
        .saturating_mul(transfers)
        .saturating_mul(naux as u64 + 1)
        .saturating_mul(np)
        .saturating_add(
            32_u64
                .saturating_mul(nk as u64)
                .saturating_mul(naux as u64)
                .saturating_mul(naux as u64),
        );
    let overflow = || {
        unsupported(
            "a Gaussian periodic job beyond the addressable range",
            "reduce the k-mesh, the basis or the cell",
        )
    };
    let one_electron = [3_u64, nk as u64, nbf as u64, nbf as u64, 16]
        .iter()
        .try_fold(1_u64, |acc, &n| acc.checked_mul(n))
        .ok_or_else(overflow)?;
    // An unrestricted state holds a second channel's coefficients, density
    // and Fock matrix at every k-point.
    let second_channel = if resolved.spin.is_some() {
        one_electron
    } else {
        0
    };
    let bound = |grid: grid::GridSettings| {
        (atoms.sites as u64)
            .saturating_mul(grid.radial as u64)
            .saturating_mul(qemicore_dft::grid::sphere::rule_len(grid.angular_degree) as u64)
    };
    let mut grid_points = [0_u64; 2];
    let mut tables = 0_u64;
    if let (Some(ks), Some(functional)) = (resolved.ks, resolved.functional.as_ref()) {
        grid_points[0] = bound(ks.grid);
        grid_points[1] = ks.reference_grid.map_or(0, bound);
        for points in grid_points {
            let points = usize::try_from(points).map_err(|_| overflow())?;
            tables = tables.saturating_add(xc::table_bytes(
                points,
                nk,
                nbf,
                functional.needs_gradient(),
            )?);
        }
    }
    let correlation = if resolved.level == Level::Mp2 {
        correlation_bytes(&atoms).ok_or_else(overflow)?
    } else {
        0
    };
    let correlation = if resolved.fragment.is_some() {
        correlation.saturating_add(fragment_bytes(nbf, nk)?)
    } else {
        correlation
    };
    let fixed = fitted_bytes
        .saturating_mul(2)
        .saturating_add(SCRATCH_ALLOWANCE_BYTES)
        .saturating_add(fit_work)
        .saturating_add(one_electron)
        .saturating_add(second_channel)
        .saturating_add(correlation);
    let required = with_tables(ctx, fixed, tables);
    ctx.memory().check(required)?;
    Ok(Need {
        atoms,
        fitted_bytes,
        pairs,
        grid_points,
        required_bytes: required,
    })
}

/// The job's bytes with its tables of Bloch-function values. The tables are
/// held when the ceiling has room for them and recomputed a batch of points
/// at a time when it has not (`xc::sample_admitted`): the same numbers, more
/// time. So they are counted whole when the job fits with them, and as one
/// batch otherwise.
fn with_tables(ctx: &Ctx, fixed: u64, tables: u64) -> u64 {
    let stored = fixed.saturating_add(tables);
    if ctx.memory().check(stored).is_ok() {
        stored
    } else {
        fixed.saturating_add(tables.min(xc::DIRECT_BYTES as u64))
    }
}

fn info(resolved: &Resolved) -> PlanInfo {
    let d = resolved.mesh.divisions;
    let mut name = match resolved.level {
        Level::Ks => resolved.spec.method.functional.clone(),
        Level::Hf => "HF".to_owned(),
        // A corrected energy names its correction: the level is what was
        // computed.
        Level::Mp2 => resolved.fragment.as_ref().map_or_else(
            || resolved.mp2.variant.name().to_owned(),
            |fragment| {
                format!(
                    "{}+Δ{}(fragment)",
                    resolved.mp2.variant.name(),
                    fragment.solver.name()
                )
            },
        ),
    };
    if resolved.spin.is_some() {
        name.insert(0, 'U');
    }
    let filling = match (resolved.settings.occupations, resolved.spin) {
        (Occupations::Fixed, None) => String::new(),
        (scheme, spin) => format!(
            ", {} occupations{}{}",
            scheme.name(),
            scheme
                .width()
                .map_or_else(String::new, |w| format!(" of width {w:e} Ha")),
            spin.map_or_else(String::new, |s| format!(
                ", unrestricted with N_alpha - N_beta = {} per cell ({} moment)",
                s.unpaired,
                if s.fixed_moment { "held" } else { "free" }
            ))
        ),
    };
    // Said only by a job that asks for them, so that every other plan reads
    // as it did.
    let frozen = match resolved.mp2.frozen {
        resolve::Frozen::Conventional => ", conventional frozen core",
        resolve::Frozen::Count(0) => "",
        resolve::Frozen::Count(_) => ", frozen core",
    };
    let refit = resolved.mp2.auxiliary.map_or_else(String::new, |set| {
        format!(", correlation integrals fitted over {set}")
    });
    let two_meshes = resolved.coarse.map_or_else(String::new, |coarse| {
        let c = coarse.divisions;
        format!(
            ", extrapolated in 1/N_k from a {}×{}×{} mesh",
            c[0], c[1], c[2]
        )
    });
    let lean = if resolved.settings.pair_storage == qemicore_gbloch::PairStorage::Unique {
        ", one fitted tensor per set of related k-pairs"
    } else {
        ""
    };
    let scheme = match resolved.settings.fit {
        qemicore_gbloch::FitScheme::Compensated => String::new(),
        qemicore_gbloch::FitScheme::RangeSeparated { omega } => {
            format!(", range-separated fit (omega {omega})")
        }
    };
    let corrected = resolved
        .fragment
        .as_ref()
        .map_or_else(String::new, |fragment| {
            format!(
                ", fragment correction ({} less MP2 in the same clusters, {} fragment(s) of the \
                 primitive cell)",
                fragment.solver.name(),
                fragment.fragments.len()
            )
        });
    let options = format!("{frozen}{refit}{two_meshes}{lean}{scheme}{corrected}");
    PlanInfo {
        level: format!(
            "{name}/{}/GTO-PBC({}×{}×{})",
            resolved.basis, d[0], d[1], d[2]
        ),
        rationale: format!(
            "pinned: {} in Gaussian Bloch functions ({}, fitted over {}) on a Γ-centred {}×{}×{} mesh{filling}{options}, {}",
            resolved.level.label(),
            resolved.basis,
            resolved.auxiliary,
            d[0],
            d[1],
            d[2],
            resolved.forces.map_or_else(
                || "task.prop = energy, energy per unit cell".to_owned(),
                |s| format!(
                    "task.prop = gradient, finite-difference forces (step {:e} Bohr{})",
                    s.step,
                    if s.richardson {
                        ", Richardson-extrapolated"
                    } else {
                        ""
                    }
                )
            )
        ),
        contract: None,
    }
}

/// What a plan says of a fragment correction; nothing for a job without one.
fn fragment_note(resolved: &Resolved, atoms: &Atoms) -> String {
    let Some(fragment) = resolved.fragment.as_ref() else {
        return String::new();
    };
    let n = atoms.functions * atoms.kpoints;
    format!(
        " The fragment correction (cell.gaussian.fragment_correction) folds the state to its \
         supercell of {n} functions, holds the supercell's two-electron integrals dense \
         (8·{n}⁴ bytes) and solves {} fragment(s) with {} and with MP2; the memory figure \
         counts the folded arrays and the bridge's workspace, and the cluster solvers admit \
         their own storage when they run.",
        fragment.fragments.len(),
        fragment.solver.name()
    )
}

/// Plan a Gaussian periodic job: the canonical document, the sizes, the
/// memory estimate and the ceilings, without computing anything.
///
/// # Errors
/// As [`validate_request`] and [`admission`], plus cancellation.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    ctx.check_cancelled()?;
    let resolved = resolved(spec)?;
    let (crystal, _) = load(ctx, &resolved.spec)?;
    let need = admission(ctx, &crystal, &resolved)?;
    let a = &need.atoms;
    let quadrature = if resolved.level == Level::Ks {
        format!(
            " The exchange–correlation quadrature adds N_g·N_k·N per cycle, with N_g at most {} points (an upper bound: the full angular rule on every radial shell of every atom, before pruning and the partition).",
            need.grid_points[0]
        )
    } else {
        String::new()
    };
    let correlation = if resolved.level == Level::Mp2 {
        " MP2 then costs O(N_k³ N_occ² N_virt² N_aux) once.".to_owned()
    } else {
        String::new()
    };
    let correlation = match resolved.forces {
        Some(stencil) => {
            let per_atom = if stencil.richardson { 12 } else { 6 };
            format!(
                "{correlation} The finite-difference forces repeat the whole calculation — lattice sums, fit, cycle — {} more times ({per_atom} per atom, the reference once more), one after another, each holding the memory figure below.",
                per_atom * a.sites + 1
            )
        }
        None => correlation,
    };
    let correlation = match resolved.coarse {
        Some(coarse) => {
            let c = coarse.divisions;
            format!(
                "{correlation} The two-mesh extrapolation runs the whole calculation once more on the {}×{}×{} mesh, before this one and released before it starts; the memory figure is this mesh's, the larger.",
                c[0], c[1], c[2]
            )
        }
        None => correlation,
    };
    let correlation = match a.correlation_auxiliary_functions {
        Some(set) => format!(
            "{correlation} The correlation integrals are fitted a second time, over {set} functions per cell of the correlation-fitting set; the memory figure counts that fit as it counts the first."
        ),
        None => correlation,
    };
    let correlation = if resolved.settings.pair_storage == qemicore_gbloch::PairStorage::Unique {
        format!(
            "{correlation} The fit keeps {} of the {} k-pair tensors it reads (cell.gaussian.pair_storage = \"unique\") and rebuilds the others when they are read; the memory figure counts the kept ones.",
            a.stored_pairs[0],
            need.pairs.count(a.kpoints)
        )
    } else {
        correlation
    };
    let correlation = match resolved.settings.fit {
        qemicore_gbloch::FitScheme::Compensated => correlation,
        qemicore_gbloch::FitScheme::RangeSeparated { omega } => format!(
            "{correlation} The density fit is range-separated (cell.gaussian.fit = \"range_separated\", omega = {omega} per Bohr): the kernel divided as erfc(omega r)/r + erf(omega r)/r, everything diffuse summed in reciprocal space alone; the memory figure counts its two sets of reciprocal weights at its own cutoff. It is faster than the default fit only for diffuse bases and slower for compact ones."
        ),
    };
    let correlation = correlation + &fragment_note(&resolved, a);
    // A pure functional fits and reads the diagonal k-pairs only, so its
    // tensors and its builds are linear in the mesh.
    let scaling = match need.pairs {
        fitting::Pairs::All => {
            "The lattice sums and the fit are built once, O(N_k² N_aux N² · images), and each Fock build costs O(N_k² N_aux N³) for the exchange, with an iteration count known only when the cycle converges."
        }
        fitting::Pairs::Diagonal => {
            "The lattice sums and the fit are built once over the diagonal k-pairs only, O(N_k N_aux N² · images) — a pure functional reads no exact exchange, so the fitted tensors grow linearly with the k-point count, not as its square — and each Fock build costs O(N_k N_aux N²) for the Coulomb term, with an iteration count known only when the cycle converges."
        }
    };
    Ok(PlanDocument {
        ecp: None,
        x2c: None,
        schema: PLAN_SCHEMA.into(),
        run_id: resolved.spec.content_hash()?.short(),
        formula: formula(&crystal)?,
        plan: info(&resolved),
        basis: BasisNeed {
            name: resolved.basis.into(),
            functions: a.functions,
            auxiliary_functions: Some(a.auxiliary_functions),
        },
        memory: MemoryNeed {
            fock: "df/gaussian-bloch".into(),
            dense_bytes: 0,
            fitted_bytes: Some(need.fitted_bytes),
            required_bytes: need.required_bytes,
            ceiling_bytes: ctx.memory().limit(),
            fits: true,
            dense_fits: true,
        },
        cost: CostEstimate::NotYet {
            not_yet: format!(
                "No calibrated timing model of the Gaussian periodic engine. {scaling} Here N_k = {}, N = {} orbital and N_aux = {} auxiliary functions per cell, N_occ = {}.{quadrature}{correlation} The memory figure counts twice the fitted tensors, the fit's reciprocal workspace, the one-electron matrices, the quadrature tables (one batch of them when the ceiling cannot hold them whole: the engine then recomputes the values at every evaluation, to the same numbers) and the MP2 tensors; it is an admission estimate and not a forecast of resident memory.",
                a.kpoints, a.functions, a.auxiliary_functions, a.occupied
            ),
        },
        calibration: Vec::new(),
        spec: resolved.spec,
    })
}

/// The non-convergence error of a state, as the engine's `run` gives it.
fn not_converged(state: report::State<'_>, settings: &Settings, stage: &str) -> QError {
    QError::ScfNoConvergence {
        iterations: settings.max_iterations,
        residual: state.residual(),
        threshold: settings.convergence,
        stage: stage.into(),
    }
}

/// The warnings a converged state carries about its own basis and fit.
fn state_warnings(state: report::State<'_>, warnings: &mut Vec<Warning>) {
    let dropped: usize = state.overlap_dropped().iter().sum();
    if dropped > 0 {
        warnings.push(Warning {
            code: LINEAR_DEPENDENCE_WARNING.into(),
            severity: Severity::Warning,
            stage: "gbloch/overlap".into(),
            message: format!(
                "{dropped} near-linearly-dependent directions of the Bloch basis were projected out over all k-points; the energy is that of the reduced basis"
            ),
        });
    }
    let kept = state
        .auxiliary_retained()
        .iter()
        .min()
        .copied()
        .unwrap_or(0);
    if kept < state.auxiliary_functions() {
        warnings.push(Warning {
            code: FIT_WARNING.into(),
            severity: Severity::Warning,
            stage: "gbloch/fit".into(),
            message: format!(
                "the Coulomb metric discarded auxiliary functions below its pivot floor: at least {kept} of {} were kept at every momentum transfer; the fit is that of the retained set",
                state.auxiliary_functions()
            ),
        });
    }
}

/// The same warning for the second fit of a `GTO-MP2` job.
fn correlation_fit_warning(correlation: &Correlation, warnings: &mut Vec<Warning>) {
    let Some((set, offered, retained)) = correlation.fit.as_ref() else {
        return;
    };
    let kept = retained.iter().min().copied().unwrap_or(0);
    if kept < *offered {
        warnings.push(Warning {
            code: FIT_WARNING.into(),
            severity: Severity::Warning,
            stage: "gbloch/fit".into(),
            message: format!(
                "the Coulomb metric of the correlation fit over {set} discarded auxiliary functions below its pivot floor: at least {kept} of {offered} were kept at every momentum transfer; the correlation integrals are those of the retained set"
            ),
        });
    }
}

/// The second-order energy of a `GTO-MP2` job: what the engine returned and
/// what the job's variant makes of it.
pub(crate) struct Correlation {
    /// `mp2::run_with`'s result: the components before any coefficient.
    pub result: mp2::Mp2Result,
    /// The variant that was asked for.
    pub variant: Mp2Variant,
    /// The variant's correlation energy per cell: the engine's total for
    /// conventional and regularised MP2, the two components under the
    /// variant's coefficients for a spin-component-scaled one.
    pub energy: f64,
    /// The mean-field energy plus [`Self::energy`].
    pub total: f64,
    /// The correlation-fitting set of a second fit, with the functions it
    /// offered and the functions kept for each momentum transfer.
    pub fit: Option<(&'static str, usize, Vec<usize>)>,
    /// The fragment correction of a job that asked for one, with the
    /// composite it gives.
    pub fragment: Option<FragmentOutcome>,
}

/// What `qemicore_embed::periodic_sie` returned for a job's fragments.
pub(crate) struct FragmentOutcome {
    /// `periodic_sie::run`'s result.
    pub correction: qemicore_embed::periodic_sie::Correction,
    /// `periodic_sie::composite` of the state's energy per cell, the
    /// k-point MP2 energy and that correction, over one cell.
    pub composite: qemicore_embed::periodic_sie::Composite,
    /// Primitive cells of the supercell.
    pub cells: usize,
    /// Basis functions of the supercell.
    pub functions: usize,
}

/// The fragment correction of a converged state: the fold, the two levels
/// in the same clusters, and the composite over the one cell the fragments
/// hold, each a library call with the job's resolved controls.
fn fragment_outcome(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    controls: &resolve::FragmentControls,
    stages: MeanField<'_>,
    periodic_mp2: f64,
) -> Result<FragmentOutcome> {
    use qemicore_embed::periodic_sie;
    let folded = periodic_sie::fold(
        ctx,
        cell,
        kpoints,
        stages.one_electron,
        stages.fitted,
        stages.state,
    )?;
    let correction = periodic_sie::run(
        ctx,
        &folded.supercell(),
        &controls.fragments,
        periodic_sie::Settings {
            solver: controls.solver,
            bath_threshold: controls.bath_threshold,
            bno_threshold: controls.bno_threshold,
            ..periodic_sie::Settings::default()
        },
    )?;
    let composite = periodic_sie::composite(folded.energy_per_cell, periodic_mp2, &correction, 1)?;
    Ok(FragmentOutcome {
        correction,
        composite,
        cells: folded.cells,
        functions: folded.overlap.rows(),
    })
}

/// The stages of a converged restricted state the correlation energy reads.
#[derive(Clone, Copy)]
struct MeanField<'a> {
    one_electron: &'a overlap::OneElectron,
    fitted: &'a fitting::Fitted,
    state: &'a rhf::RhfResult,
}

/// The second-order energy of a converged state as the job asked for it:
/// the engine's `mp2::run_with` over the mean field's fit, or over a second
/// fit of the same cell and mesh when a correlation-fitting set is named.
fn correlate(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    resolved: &Resolved,
    frozen: usize,
    stages: MeanField<'_>,
) -> Result<Correlation> {
    let MeanField {
        one_electron,
        fitted,
        state,
    } = stages;
    let variant = resolved.mp2.variant;
    let regulariser = match variant {
        Mp2Variant::Kappa { kappa } => mp2::Regulariser::Kappa(kappa),
        Mp2Variant::SigmaSquared { sigma } => mp2::Regulariser::SigmaSquared(sigma),
        Mp2Variant::Plain | Mp2Variant::Scs | Mp2Variant::Sos | Mp2Variant::Scaled { .. } => {
            mp2::Regulariser::None
        }
    };
    let options = mp2::Mp2Options {
        frozen,
        regulariser,
        correlation_fit: resolved.mp2.auxiliary.is_some(),
    };
    // The engine's refusal of frozen bands that cross the correlated ones,
    // which only the converged bands can show, under the job's name for it.
    let named = |error: QError| match error {
        QError::InvalidInput { field, message } if field == "gbloch.mp2.frozen" => {
            invalid("cell.gaussian.mp2.frozen_core", &message)
        }
        other => other,
    };
    let (result, fit) = match resolved.mp2.auxiliary {
        Some(set) => {
            let second = Cell::new(ctx, cell.crystal(), 0, resolved.basis, set)?;
            let refitted = fitting::run(ctx, &second, kpoints, one_electron, &resolved.settings)?;
            let result = mp2::run_with(ctx, kpoints, &refitted, state, &options).map_err(named)?;
            let kept = (set, refitted.auxiliary_functions, refitted.rank.clone());
            (result, Some(kept))
        }
        None => (
            mp2::run_with(ctx, kpoints, fitted, state, &options).map_err(named)?,
            None,
        ),
    };
    let (energy, total) = match variant {
        Mp2Variant::Scs | Mp2Variant::Sos | Mp2Variant::Scaled { .. } => {
            let (opposite, same) = variant.spin_scaling();
            let energy = opposite * result.opposite_spin + same * result.same_spin;
            (energy, state.energy_total + energy)
        }
        Mp2Variant::Plain | Mp2Variant::Kappa { .. } | Mp2Variant::SigmaSquared { .. } => {
            (result.energy_correlation, result.energy_total)
        }
    };
    // The door admitted the correction on conventional MP2 over the mean
    // field's fit alone, so `energy` is the k-point MP2 energy the fragments'
    // own MP2 is subtracted against.
    let fragment = resolved
        .fragment
        .as_ref()
        .map(|controls| fragment_outcome(ctx, cell, kpoints, controls, stages, energy))
        .transpose()?;
    Ok(Correlation {
        result,
        variant,
        energy,
        total,
        fit,
        fragment,
    })
}

/// What the engine returned for one job.
enum Computed {
    /// Restricted Hartree–Fock, and MP2 on it when asked.
    Hf(rhf::RhfResult, Option<Correlation>),
    /// Unrestricted Hartree–Fock.
    Uhf(uhf::UhfResult),
    /// Restricted Kohn–Sham.
    Rks(qemicore_gbloch::rks::RksResult),
    /// Unrestricted Kohn–Sham.
    Uks(uks::UksResult),
}

impl Computed {
    fn state(&self) -> report::State<'_> {
        match self {
            Self::Hf(state, _) => report::State::Restricted(state),
            Self::Uhf(state) => report::State::Unrestricted(state),
            Self::Rks(ks) => report::State::Restricted(&ks.state),
            Self::Uks(ks) => report::State::Unrestricted(&ks.state),
        }
    }

    fn ks(&self) -> Option<report::Ks<'_>> {
        match self {
            Self::Rks(ks) => Some(report::Ks::Restricted(ks)),
            Self::Uks(ks) => Some(report::Ks::Unrestricted(ks)),
            Self::Hf(..) | Self::Uhf(_) => None,
        }
    }

    fn mp2(&self) -> Option<&Correlation> {
        match self {
            Self::Hf(_, correlation) => correlation.as_ref(),
            _ => None,
        }
    }

    const fn stage(&self) -> &'static str {
        match self {
            Self::Hf(..) => "gbloch/rhf",
            Self::Uhf(_) => "gbloch/uhf",
            Self::Rks(_) => "gbloch/rks",
            Self::Uks(_) => "gbloch/uks",
        }
    }
}

/// The engine's own entry point for a resolved job, called as a caller of
/// the library would call it: `attempt` for each mean field, so that an
/// unconverged state comes back with its history, and for MP2 the stages of
/// `rhf::run` by hand so that the fitted tensors are kept for the
/// correlation energy.
///
/// # Errors
/// Whatever the engine refuses.
fn compute(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    resolved: &Resolved,
    frozen: usize,
) -> Result<(Computed, Option<fitting::Separation>)> {
    let settings = &resolved.settings;
    if matches!(
        settings.fit,
        qemicore_gbloch::FitScheme::RangeSeparated { .. }
    ) && resolved.level != Level::Mp2
    {
        return separated(ctx, cell, kpoints, resolved);
    }
    let ks = || -> Result<_> {
        match (resolved.functional.as_ref(), resolved.ks.as_ref()) {
            (Some(functional), Some(controls)) => Ok((functional.as_ref(), controls)),
            _ => Err(QError::Internal {
                location: "periodic::gaussian::compute".into(),
                message: "a GTO-DFT job was resolved without its functional".into(),
            }),
        }
    };
    let mut separation = None;
    let computed = match (resolved.level, resolved.spin) {
        (Level::Hf, None) => Computed::Hf(rhf::attempt(ctx, cell, kpoints, settings)?, None),
        (Level::Hf, Some(spin)) => Computed::Uhf(uhf::attempt_from(
            ctx,
            cell,
            kpoints,
            settings,
            spin,
            resolved.initial_moments.as_deref().unwrap_or(&[]),
        )?),
        (Level::Ks, None) => {
            let (functional, controls) = ks()?;
            Computed::Rks(qemicore_gbloch::rks::attempt(
                ctx, cell, kpoints, functional, settings, controls,
            )?)
        }
        (Level::Ks, Some(spin)) => {
            let (functional, controls) = ks()?;
            Computed::Uks(uks::attempt_from(
                ctx,
                cell,
                kpoints,
                functional,
                settings,
                controls,
                spin,
                resolved.initial_moments.as_deref().unwrap_or(&[]),
            )?)
        }
        (Level::Mp2, _) => {
            let one_electron = overlap::run(ctx, cell, kpoints, settings)?;
            let fitted = fitting::run(ctx, cell, kpoints, &one_electron, settings)?;
            separation = fitted.separation;
            let state = rhf::solve(ctx, cell, kpoints, &one_electron, &fitted, settings)?;
            let correlation = if state.converged {
                Some(correlate(
                    ctx,
                    cell,
                    kpoints,
                    resolved,
                    frozen,
                    MeanField {
                        one_electron: &one_electron,
                        fitted: &fitted,
                        state: &state,
                    },
                )?)
            } else {
                None
            };
            Computed::Hf(state, correlation)
        }
    };
    Ok((computed, separation))
}

/// A mean field on the range-separated fit, by the stages of the engine's
/// own entry points (`rhf::attempt`, `uhf::attempt_from`, `rks::attempt` and
/// `uks::attempt_from` without a second quadrature, which the door refuses
/// with this fit) so that the fit, and with it the cutoffs it summed to, is
/// in hand. The spin state and the site moments those entry points check
/// first were admitted with the structure.
///
/// # Errors
/// Whatever the engine refuses.
fn separated(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    resolved: &Resolved,
) -> Result<(Computed, Option<fitting::Separation>)> {
    let settings = &resolved.settings;
    let moments = resolved.initial_moments.as_deref().unwrap_or(&[]);
    Ok(
        match (
            resolved.functional.as_ref(),
            resolved.ks.as_ref(),
            resolved.spin,
        ) {
            (Some(functional), Some(controls), spin) => {
                let functional = functional.as_ref();
                let pairs = fitting::Pairs::for_exchange(functional.exact_exchange());
                let prepared = qemicore_gbloch::rks::prepare_pairs(
                    ctx, cell, kpoints, functional, settings, controls, pairs,
                )?;
                let separation = prepared.fitted.separation;
                let computed = match spin {
                    None => Computed::Rks(qemicore_gbloch::rks::solve(
                        ctx, cell, kpoints, functional, &prepared, settings,
                    )?),
                    Some(spin) => Computed::Uks(uks::solve_from(
                        ctx, cell, kpoints, functional, &prepared, settings, spin, moments,
                    )?),
                };
                (computed, separation)
            }
            (_, _, spin) => {
                let one_electron = overlap::run(ctx, cell, kpoints, settings)?;
                let fitted = fitting::run(ctx, cell, kpoints, &one_electron, settings)?;
                let computed = match spin {
                    None => Computed::Hf(
                        rhf::solve(ctx, cell, kpoints, &one_electron, &fitted, settings)?,
                        None,
                    ),
                    Some(spin) => Computed::Uhf(uhf::solve_from(
                        ctx,
                        cell,
                        kpoints,
                        &one_electron,
                        &fitted,
                        settings,
                        spin,
                        moments,
                    )?),
                };
                (computed, fitted.separation)
            }
        },
    )
}

/// The engine's force driver for a resolved gradient job, called as a caller
/// of the library would call it.
///
/// # Errors
/// Whatever `qemicore_gbloch::forces::run` refuses.
pub(crate) fn forces(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    resolved: &Resolved,
    stencil: qemicore_gbloch::forces::Stencil,
) -> Result<qemicore_gbloch::forces::ForcesResult> {
    use qemicore_gbloch::forces::{self, Method};
    let moments = resolved.initial_moments.as_deref().unwrap_or(&[]);
    let method = match (
        resolved.level,
        resolved.spin,
        resolved.functional.as_ref(),
        resolved.ks,
    ) {
        (Level::Hf, None, _, _) => Method::Rhf,
        (Level::Hf, Some(spin), _, _) => Method::Uhf {
            spin,
            initial_moments: moments,
        },
        (Level::Ks, None, Some(functional), Some(ks)) => Method::Rks {
            functional: functional.as_ref(),
            ks,
        },
        (Level::Ks, Some(spin), Some(functional), Some(ks)) => Method::Uks {
            functional: functional.as_ref(),
            ks,
            spin,
            initial_moments: moments,
        },
        _ => {
            return Err(QError::Internal {
                location: "periodic::gaussian::forces".into(),
                message:
                    "a gradient job reached the force driver without a method it differentiates"
                        .into(),
            });
        }
    };
    forces::run(ctx, cell, kpoints, method, &resolved.settings, stencil)
}

/// The coarser mesh of a two-mesh extrapolation, run before the job's own
/// and released before it starts: only its energies are kept. `None` for a
/// job on one mesh.
///
/// # Errors
/// Whatever the engine refuses, and `SCF_NO_CONV` naming the coarse mesh.
fn coarse_run(
    ctx: &Ctx,
    cell: &Cell<'_>,
    resolved: &Resolved,
    frozen: usize,
) -> Result<Option<qemicore_common::schema::cell::GaussianBlochMeshEnergy>> {
    let Some(mesh) = resolved.coarse else {
        return Ok(None);
    };
    let points = KPoints::new(ctx, cell, mesh)?;
    let (computed, _) = compute(ctx, cell, &points, resolved, frozen)?;
    let state = computed.state();
    if !state.converged() {
        return Err(not_converged(
            state,
            &resolved.settings,
            &format!("{} (coarse mesh)", computed.stage()),
        ));
    }
    Ok(Some(report::mesh_energy(&points, state, computed.mp2())))
}

/// Run a Gaussian periodic job.
///
/// A request the door refuses, a structure that does not parse, the memory
/// budget exceeded, and cancellation are errors, as they are for `plan`.
/// What the engine refuses once it runs — a cycle that does not converge, a
/// metallic state with fixed occupations, a linearly dependent basis — is a
/// failed result, carrying the unconverged state when there is one.
///
/// Under smearing `energy.total` is the free energy `F = E − σS` the cycle
/// minimises, as on the plane-wave route; the internal energy, the entropy,
/// the Fermi levels and the zero-width estimate are in the block.
///
/// # Errors
/// As [`validate_request`] and [`admission`], plus cancellation.
pub(crate) fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    ctx.check_cancelled()?;
    let resolved = resolved(spec)?;
    let (crystal, cell_result) = load(ctx, &resolved.spec)?;
    let frozen = admission(ctx, &crystal, &resolved)?.atoms.frozen;
    let id = resolved.spec.content_hash()?.short();
    let started = Instant::now();
    let mut result = CalcResult::failed(
        crate::run_info(ctx, &id, 0.),
        formula(&crystal)?,
        unsupported("Gaussian periodic calculation not completed", "internal"),
    );
    result.run.engine = ENGINE.into();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
    result.plan = info(&resolved);
    result.cell = Some(cell_result);

    let calculation = (|| -> Result<()> {
        let cell = build_cell(ctx, &crystal, &resolved)?;
        let kpoints = KPoints::new(ctx, &cell, resolved.mesh)?;
        let settings = &resolved.settings;
        let coarse = coarse_run(ctx, &cell, &resolved, frozen)?;
        let (computed, separation) = compute(ctx, &cell, &kpoints, &resolved, frozen)?;
        let state = computed.state();
        let ks = computed.ks();
        let correlation = computed.mp2();
        let mut block = report::block(&resolved, &kpoints, state, ks, correlation);
        block.fit = separation.as_ref().map(report::fit_block);
        result.diag.converged = state.converged();
        result.diag.iterations = u32::try_from(state.iterations()).unwrap_or(u32::MAX);
        result.diag.residual = state.residual();
        if let (Some(homo), Some(lumo)) = (block.valence_maximum_ha, block.conduction_minimum_ha) {
            result.diag.homo = Some(homo);
            result.diag.lumo = Some(lumo);
        }
        result.gaussian_bloch = Some(block);
        if !state.converged() {
            return Err(not_converged(state, settings, computed.stage()));
        }
        state_warnings(state, &mut result.warnings);
        if let Some(correlation) = correlation {
            correlation_fit_warning(correlation, &mut result.warnings);
        }
        let correlation_energy = correlation.map(|c| c.energy);
        let reported = state.reported();
        result.energy = Energies {
            total: reported + correlation_energy.unwrap_or(0.0),
            scf: reported,
            nuclear: state.nuclear_repulsion(),
            correlation: correlation_energy,
        };
        let extrapolated = coarse
            .map(|coarse| {
                report::finite_size(coarse, report::mesh_energy(&kpoints, state, correlation))
            })
            .transpose()?;
        if let Some(found) = extrapolated.as_ref() {
            result.energy.total = found.total_ha;
            result.energy.scf = found.scf_ha;
            result.energy.correlation = found.correlation_ha;
        }
        report::composite_energy(&mut result.energy, correlation);
        let found = extrapolated.as_ref();
        result.unc = report::budget(resolved.level, state, ks, correlation, found);
        if let Some(block) = result.gaussian_bloch.as_mut() {
            block.finite_size = extrapolated;
        }
        if let Some(stencil) = resolved.forces {
            let found = forces(ctx, &cell, &kpoints, &resolved, stencil)?;
            let gradient: Vec<[f64; 3]> = found.forces.iter().map(|f| f.map(|c| -c)).collect();
            result.gradient = Some(crate::execute::gradient_block(
                gradient,
                "finite-difference",
                Some(stencil.step),
            ));
            if let Some(block) = result.gaussian_bloch.as_mut() {
                block.forces = Some(report::forces_block(&found));
            }
        }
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
    }
    result.remediation = crate::remediation::suggest(&result, spec);
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    Ok((result, Exports::default()))
}

/// Whether a stored result can answer a Gaussian periodic request. The key
/// already holds every control; what is checked is that the document is one
/// this module wrote and finished.
pub(crate) fn cache_is_current(result: &CalcResult) -> bool {
    result.status != Status::Fail && result.gaussian_bloch.is_some() && result.diag.converged
}

/// What the capability document says of the Gaussian periodic engine: every
/// list, default and ceiling read from the constants the door and the
/// engine enforce.
#[allow(clippy::too_many_lines)] // One member per line of the document.
pub(crate) fn capabilities() -> Value {
    let defaults = Settings::default();
    let ks = KsSettings::default();
    // Built apart from the document below, which is at the depth the macro
    // expands to.
    let pair_storage = json!({
    "member": "cell.gaussian.pair_storage",
    "values": resolve::PAIR_STORAGES.map(|(name, _)| name),
    "default": "every",
    "unique": "one fitted tensor for each set of k-pairs related by transposition and time reversal, the others rebuilt when they are read (qemicore_gbloch::PairStorage::Unique): about N_k^2/4 tensors on a large mesh, N_k (N_k + 1)/2 on a mesh whose points are all their own inverses",
    "why_opt_in": "the rebuilt tensor agrees with the one the default storage sums on its own to rounding (at most 8.2e-14 per element measured), not to the bit; energies agreed within 8.9e-16 Hartree, so the default is the storage every recorded number was made with",
    "written_back": "only when it names unique",
    "refused": "on task.prop = gradient, where the finite-difference forces were not measured on it",
    "measured": "3.6 to 3.8 times less tensor memory on meshes with points that are not their own inverses, 1.8 times on a 2x2x2 mesh",
    "reported": "gaussian_bloch.pair_storage: the pairs held, the tensors kept, their bytes and the bytes of the default storage; the plan's memory figure counts the kept tensors"
    });
    let mut document = json!({
        "methods": METHODS,
        "engine": ENGINE,
        "library": "qemicore-gbloch",
        "request": "method.method = \"GTO-HF\", \"GTO-DFT\" or \"GTO-MP2\", method.basis (a Gaussian orbital basis), method.functional for GTO-DFT, cell.gaussian with its kmesh; structure as CIF or POSCAR",
        "selector": "explicit: a [cell] job with a molecular method name is refused, never routed here",
        "functionals": FUNCTIONALS,
        "functional_aliases": {"LDA": ["SVWN", "LSDA"]},
        "refused_functionals": "meta-GGAs (SCAN, r2SCAN, TPSS, ...), range-separated hybrids and nonlocal correlation (wB97M-V), each in the engine's own words; composed method.xc; every other functional as not validated",
        "all_electron": true,
        "reference": "restricted (RHF, RKS) by default: a neutral cell with an even electron count and a gap under fixed occupations; unrestricted (UHF, UKS) with cell.gaussian.spin",
        "exchange_contraction": {
            "member": "cell.gaussian.exchange_contraction",
            "values": resolve::EXCHANGE_CONTRACTIONS.map(|(name, _)| name),
            "default": "density",
            "orbitals": "the fitted exchange matrix contracted with the occupied orbitals scaled by the square roots of their occupations: N^2 N_occ work per auxiliary function and k-pair in place of 2 N^3 (qemicore_gbloch::ExchangeContraction::Orbitals)",
            "why_opt_in": "the two contractions are one matrix up to the order of the floating-point sums: energies agree to about 1e-13 Hartree, not to the bit, so the default is the contraction every recorded number was made with",
            "written_back": "only when it names orbitals",
            "refused": "on a functional without exact exchange, which builds no exchange matrix",
            "measured": "3 to 5 times faster on one exchange build; under 1 per cent of a 2x2x2 job and about 10 per cent of a 3x3x3 job, because the fit dominates"
        },
        "occupations": {
            "block": "cell.gaussian.occupations = {kind, width_ha, order}",
            "kinds": ["fixed", "fermi_dirac", "gaussian", "methfessel_paxton", "cold"],
            "default": "fixed, written as absent",
            "min_width_ha": occupations::MIN_WIDTH,
            "max_width_ha": occupations::MAX_WIDTH,
            "methfessel_paxton_order": {"required": true, "min": 1, "max": occupations::MAX_METHFESSEL_PAXTON_ORDER},
            "non_monotone": "methfessel_paxton and cold occupations are not monotone in the Fermi level: every root of the electron count is found and a second root that fills the bands differently refuses the filling",
            "zero_width_estimate": "(E + F)/2 for fermi_dirac and gaussian, [E + (2N+1)F]/(2N+2) for methfessel_paxton of order N, (E + 2F)/3 for cold",
            "refused": "any smearing on GTO-MP2; an order on any scheme but methfessel_paxton",
            "cell": "an odd electron count is accepted with smearing; one Fermi level over the mesh, or one per spin channel when a moment is held",
            "energy_reported": "the free energy F = E - sigma S, as on the plane-wave route; the internal energy, the entropy, the Fermi levels and the zero-width estimate (E + F)/2 are in gaussian_bloch.smearing"
        },
        "spin": {
            "block": "cell.gaussian.spin = {unpaired, fixed_moment}",
            "unpaired": "N_alpha - N_beta per cell",
            "fixed_moment_default": true,
            "free_moment": "needs smearing: both channels share one Fermi level and the moment is whatever minimises the free energy",
            "methods": ["GTO-HF (UHF)", "GTO-DFT (UKS)"],
            "refused": "GTO-MP2 (no unrestricted periodic MP2), mol.mult (the spin is cell.gaussian.spin), a moment the electron count's parity does not allow, a held moment that empties the beta channel under smearing",
            "initial_moments": "cell.gaussian.initial_moments: one site moment per atom (Bohr magnetons, |m| at most Z, summing to unpaired) for the start P_alpha,beta = P/2 +- (1/2) sum_A m_A Q_A (uhf::attempt_from, uks::attempt_from): the broken-symmetry start of an antiferromagnet; requires cell.gaussian.spin",
            "result": "gaussian_bloch.spin: the moment, each channel's electrons, gap and (size-bounded) band energies, the initial moments as given, the Mulliken site moments reached, and with fixed occupations the spin contamination per cell and <S^2> of the Born-von Karman crystal"
        },
        "properties": PROPERTIES,
        "energy_reported": report::REPORTED,
        "periodicity": "three periodic axes only; slabs, wires and isolated cells are refused",
        "kmesh": {
            "centering": "gamma, unreduced, every point of weight 1/N_k",
            "max_points": gcell::MAX_K_POINTS,
            "shifted_meshes": false
        },
        "auxiliary": {
            "default": crate::settings::JK_FITTING_SETS[0],
            "accepted": crate::settings::JK_FITTING_SETS,
            "refused": "correlation-fitting (RI) sets: the one set fits the mean field, and MP2 reads the same tensors unless cell.gaussian.mp2.auxiliary names a second fit",
            "mp2_fitting": report::MP2_FITTING
        },
        "mp2": {
            "block": "cell.gaussian.mp2 = {variant, kappa, sigma, frozen_core, auxiliary}, on GTO-MP2 only",
            "library": "qemicore_gbloch::mp2::run_with; run_with at its defaults is mp2::run to the bit",
            "variants": resolve::MP2_VARIANTS,
            "default": "MP2: conventional, every band correlated, over the mean field's fit; the block is then written as absent and the job keeps the identity it had",
            "coefficients": {
                "SCS-MP2": {"opposite_spin": qemicore_corr::mp2::variant::SCS_OPPOSITE_SPIN,
                            "same_spin": qemicore_corr::mp2::variant::SCS_SAME_SPIN},
                "SOS-MP2": {"opposite_spin": qemicore_corr::mp2::variant::SOS_OPPOSITE_SPIN,
                            "same_spin": 0.0}
            },
            "regularisation": {
                "kappa-MP2": {"field": "cell.gaussian.mp2.kappa", "default": qemicore_corr::mp2::variant::KAPPA_RECOMMENDED,
                              "units": "1/Hartree", "factor": "(1 - exp(-kappa*gap))^2 on every pair term"},
                "sigma2-MP2": {"field": "cell.gaussian.mp2.sigma", "default": qemicore_corr::mp2::variant::SIGMA_SQUARED_RECOMMENDED,
                               "units": "1/Hartree^2", "factor": "1 - exp(-sigma*gap^2) on every pair term"}
            },
            "frozen_core": "a count of bands per cell from the lowest, \"conventional\" (qemicore_corr::mp2::conventional_frozen_core summed over the atoms of the cell) or \"none\"; bands are frozen by index, so the frozen set must be separated in energy from the correlated bands over the whole mesh, and a job whose bands are not is a failed result",
            "auxiliary": {
                "member": "cell.gaussian.mp2.auxiliary",
                "accepted": crate::settings::RI_FITTING_SETS,
                "does": "a second fit of the same cell and mesh over a correlation-fitting set, read by the correlation integrals alone; the mean field keeps cell.gaussian.auxiliary"
            },
            "result": "gaussian_bloch.mp2: same_spin_ha and opposite_spin_ha before any coefficient on every GTO-MP2 result (the regularised components for a regularised variant); variant = {name, coefficients, kappa or sigma, conventional} for a named variant; frozen_bands; correlation_auxiliary and the functions its fit kept; energy.correlation is the variant's total",
            "refused": "the block on GTO-HF and GTO-DFT; kappa or sigma on a variant that does not read it; a strength that is not finite and positive; a frozen core that leaves no band to correlate; a JK set as the correlation-fitting set; method.frozen_core and method.mp2 (the periodic members are in cell.gaussian.mp2); unrestricted and smeared references, as for conventional GTO-MP2",
            "not_validated": "no published periodic SCS, SOS or regularised MP2 energy has been reproduced; the coefficients and strengths were fitted for molecules"
        },
        "finite_size": {
            "block": "cell.gaussian.finite_size = {coarse_kmesh}",
            "library": "qemicore_gbloch::finite_size::run on the two runs' energies",
            "does": "runs the energy on coarse_kmesh, then on cell.gaussian.kmesh, and extrapolates the self-consistent and the correlation energy separately as E_inf = E_fine + (E_fine - E_coarse) N_coarse / (N_fine - N_coarse)",
            "methods": ["GTO-HF", "GTO-MP2", "GTO-DFT with a hybrid functional"],
            "energy_reported": "the extrapolated energy per cell; gaussian_bloch.finite_size holds both runs, the steps and the uncertainty, and the rest of gaussian_bloch describes the finer mesh",
            "uncertainty": report::FINITE_SIZE_NOTE,
            "evidence": "heuristic",
            "refused": "a functional without exact exchange (its mesh error is not a power law in 1/N_k); smeared occupations; task.prop = gradient; meshes that are not in one ratio, greater than one, along every axis (2x2x2 with 3x3x3 or 4x4x4; 2x2x1 with 4x4x2)",
            "cost": "one more complete calculation on the coarser mesh"
        },
        "controls": {
            "block": "cell.gaussian",
            "eta": defaults.eta,
            "pair_threshold": defaults.pair_threshold,
            "short_range_threshold": defaults.short_range_threshold,
            "reciprocal_threshold": defaults.reciprocal_threshold,
            "metric_threshold": defaults.metric_threshold,
            "linear_dependency_threshold": defaults.linear_dependency_threshold,
            "convergence": defaults.convergence,
            "max_iterations": defaults.max_iterations,
            "grid": {"radial": ks.grid.radial, "angular_degree": ks.grid.angular_degree, "prune": ks.grid.prune, "read_by": "GTO-DFT only"},
            "reference_grid": "optional, GTO-DFT only: the exchange-correlation energy of the converged density on a second grid, reported as a measured term",
            "eigenvalues": true,
            "identity": "every control is written into the canonical document at its value; the block is absent from every other job"
        },
        "not_settable": {
            "condition_refusal": defaults.condition_refusal,
            "diis_space": defaults.diis_space,
            "minimum_gap_hartree": defaults.minimum_gap,
            "value_threshold": ks.value_threshold
        },
        "ceilings": {
            "basis_functions_per_cell": gcell::MAX_BASIS_FUNCTIONS,
            "auxiliary_functions_per_cell": gcell::MAX_AUXILIARY_FUNCTIONS,
            "orbital_angular_momentum": gcell::MAX_ORBITAL_ANGULAR_MOMENTUM,
            "auxiliary_angular_momentum": gcell::MAX_AUXILIARY_ANGULAR_MOMENTUM,
            "grid_points_per_cell": grid::MAX_GRID_POINTS,
            "ks_elements": "H to Kr",
            "eigenvalue_record": MAX_EIGENVALUES
        },
        "refused_at_run_time": {
            "metal": format!("a converged state whose gap is below {} Hartree under fixed occupations: name a smearing in cell.gaussian.occupations", defaults.minimum_gap),
            "linear_dependence": "an eigenvalue of S(k) below condition_refusal; above it, directions below linear_dependency_threshold are projected out and counted"
        },
        "refused": [
            "a charged cell (mol.charge)", "mol.mult (the spin of a cell is cell.gaussian.spin)", "a slab, wire or isolated cell",
            "every task.prop but energy and gradient: the engine has finite-difference forces but no stress, optimizer or Hessian",
            "task.prop = gradient on GTO-MP2", "task.prop = gradient without cell.gaussian.convergence stated at or below forces::MAX_CONVERGENCE",
            "task.target: no measured ladder exists for this engine",
            "a correlation-fitting auxiliary set for the mean field", "a basis-set ladder",
            "method.frozen_core and method.mp2 (a periodic MP2 job's are cell.gaussian.mp2)",
            "method.xc, solvent, embedding, ECP, nuclear models, engine and params blocks",
            "every block of another periodic method"
        ],
        "result": {
            "block": "gaussian_bloch",
            "energy_total": "per unit cell",
            "accuracy": {
                "nuclear_ewald_bound": report::BOUND_STATEMENT,
                "lattice_sum_estimate": report::ESTIMATE_STATEMENT
            },
            "quadrature": "GTO-DFT: the grid, its electron count and, with a reference grid, the measured change of the exchange-correlation energy",
            "smearing": "gaussian_bloch.smearing: kind, width, Fermi levels, entropy, -sigma S, internal, free and zero-width energies, and the occupations [channel][k][band] unless cell.gaussian.eigenvalues = false",
            "spin": "gaussian_bloch.spin: unpaired, fixed_moment, the moment the densities hold, and per channel the electrons, occupied bands (fixed occupations), gap and band energies",
            "warnings": [LINEAR_DEPENDENCE_WARNING, FIT_WARNING],
            "budget": "the lattice-sum estimate (heuristic), the Ewald bound (bound) and the measured quadrature term; the auxiliary-basis, k-mesh, basis-set and method errors are omitted, so no total is reported"
        },
        "plan": {
            "memory": "twice fitting::formal_bytes_for of the k-pairs the fit holds (every pair, N_k² of them, for Hartree-Fock, a hybrid and MP2; the N_k diagonal pairs for a pure functional), the fit's reciprocal workspace at an upper bound on its vectors, the one-electron matrices (twice for an unrestricted job, for the second channel's matrices), the quadrature tables at an upper bound on their points when the ceiling holds the job with them and one batch of their values (xc::DIRECT_BYTES) when it does not, and the MP2 tensors",
            "cost": "explicit unknown",
            "scratch_allowance_bytes": SCRATCH_ALLOWANCE_BYTES
        },
        "forces": {
            "request": "task.prop = \"gradient\" on GTO-HF or GTO-DFT, restricted or unrestricted, with or without smearing",
            "method": "finite-difference (qemicore_gbloch::forces::run): not analytic, and labelled so in gaussian_bloch.forces.method and gradient.method",
            "differentiated": "the energy per cell with fixed occupations, the free energy E - sigma S with smearing",
            "block": "cell.gaussian.forces = {step_bohr, richardson}, resolved and written into the identity",
            "default_step_bohr": qemicore_gbloch::forces::DEFAULT_STEP,
            "min_step_bohr": qemicore_gbloch::forces::MIN_STEP,
            "max_step_bohr": qemicore_gbloch::forces::MAX_STEP,
            "default_richardson": true,
            "convergence": format!("cell.gaussian.convergence must be stated at or below {:e} Hartree; the engine's default is refused, not tightened", qemicore_gbloch::forces::MAX_CONVERGENCE),
            "max_atoms": qemicore_gbloch::forces::MAX_ATOMS,
            "evaluations": "6 per atom (12 with Richardson) plus the reference, after the job's own state",
            "result": "gaussian_bloch.forces: forces, central differences, per-component error estimates (Richardson), net force, evaluations, worst residual; gradient: -F",
            "refused": "stress; GTO-MP2; a stencil point whose projected directions or moment differ from the reference's (a failed result)"
        },
        "certified_error_bound": false
    });
    document["pair_storage"] = pair_storage;
    document["fragment_correction"] = json!({
    "member": "cell.gaussian.fragment_correction",
    "library": "qemicore_embed::periodic_sie (fold, run, composite)",
    "request": "GTO-MP2 with fixed occupations on a Γ-centred mesh, conventional all-electron MP2 over the mean field's fit",
    "controls": {
        "fragments": "lists of atoms of the primitive cell, numbered from one, disjoint and together holding every atom; no default",
        "solver": {"values": resolve::FRAGMENT_SOLVERS.map(|(name, _)| name), "default": resolve::FRAGMENT_SOLVERS[0].0},
        "bath_threshold": {"default": qemicore_embed::periodic_sie::Settings::default().bath_threshold, "range": "(0, 0.1]"},
        "bno_threshold": {"default": qemicore_embed::periodic_sie::Settings::default().bno_threshold, "range": "[0, 1]; zero makes every cluster the whole supercell"}
    },
    "max_supercell_functions": qemicore_embed::periodic_sie::MAX_FUNCTIONS,
    "composite": "E/cell = E_HF + E_MP2(k-mesh) + sum over fragments of [E_x(high) - E_x(MP2)], both fragment energies from the same clusters; energy.total of the result is the composite",
    "statement": report::FRAGMENT_STATEMENT,
    "reported": "gaussian_bloch.fragment_correction: every term of the composite per primitive cell (Hartree-Fock, periodic MP2, fragment high level and its (T) part, fragment MP2, correction, correlation, total), each fragment's cluster sizes and shares, the supercell's cells and functions, whether every cluster is the whole supercell, the Fock defect, the gap and the Madelung constant",
    "written_back": "the block whole, resolved, only on a job that sets it",
    "plan": "the memory figure adds the folded supercell (its dense integrals) and periodic_sie::workspace_bytes; the cluster solvers admit their own storage when they run",
    "refused": "GTO-HF and GTO-DFT; smearing and spin (refused on GTO-MP2); every member of cell.gaussian.mp2 (variant, frozen core, second fit); cell.gaussian.pair_storage = unique and cell.gaussian.fit = range_separated (the fold was not measured on them); cell.gaussian.finite_size; a supercell above the function ceiling; fragments naming an atom outside the primitive cell, leaving one out or holding one twice; a solver other than ccsd(t) or ccsd; gradients (GTO-MP2 has none)",
    "budget_omits": report::FRAGMENT_OMISSION
    });
    document["fit"] = json!({
    "member": "cell.gaussian.fit",
    "values": resolve::FIT_SCHEMES,
    "default": "compensated",
    "omega": {"member": "cell.gaussian.fit_omega", "default": qemicore_gbloch::FitScheme::DEFAULT_OMEGA, "range": resolve::FIT_OMEGA_RANGE, "units": "Bohr^-1"},
    "range_separated": "the Coulomb kernel divided as erfc(omega r)/r + erf(omega r)/r (qemicore_gbloch::FitScheme::RangeSeparated): compact auxiliary primitives and orbital pairs (exponent above omega^2) summed in both spaces, everything diffuse in reciprocal space alone; cell.gaussian.eta is not read and is refused",
    "why_opt_in": "both fits sum the same integrals and cut different terms, so energies differ at the level of the lattice-sum truncations (fit-error level, not rounding); the compensated fit is the one every recorded number was made with",
    "written_back": "only when it names range_separated, with the omega it resolved to; eta is then left out",
    "refused": "task.prop = gradient (finite-difference forces not measured on it); cell.gaussian.reference_grid (the second quadrature is measured by the engine's entry point, which does not return the fit); an explicit cell.gaussian.eta; fit_omega without the range-separated fit or outside its range",
    "measured": "fit alone, one core, default thresholds: 11 to 16 times faster for rock-salt LiH in full STO-3G (a diffuse basis), 2.3 times for a hydrogen chain in 6-31G, 0.7 to 0.8 times (slower) for compact hydrogen cells; the reciprocal weights take 4 to 5 times the memory, the fitted tensors the same",
    "reported": "gaussian_bloch.fit: scheme, omega, the real-space and plane-wave cutoffs the fit summed to, compact and diffuse auxiliary primitive counts, and the engine's continuum-limit bound at those cutoffs (short-range, long-range, total); the plan's memory figure counts two sets of reciprocal weights at the scheme's own cutoff",
    "known_limitation_of_the_default": "with a diffuse orbital basis the compensated fit at default thresholds is less accurate than its short-range threshold suggests: rock-salt LiH in full STO-3G at the zone centre, 6.1e-7 Hartree in the fitted integrals. The fit's own estimate of one fitted integral adds the short-range remainders over the translations and is above the measured error by 2 to 4 times on the cells measured (2.1e-6 there); it is an estimate of the three-centre sums and does not follow an ill-conditioned metric: with short_range_threshold loosened to 1e-7 the fitted integrals of that cell are off by 9.1e-4 against an estimate of 2.0e-4. The reported figure (gaussian_bloch.lattice_sum_estimate) is of the energy per cell: the cut of the orbital pairs weighted by the electron count, and for the fit twice a first-order bound at the reported density (Fitted::energy_bound) that contracts those remainders with the density and its fitting coefficients. It is above the measured change of the energy on every case measured, by 5 to 165 times, so it is loose; the weighting by the electron count it replaced was below the measured change on one unrestricted case; it costs one extra exchange-like contraction per SCF (rock-salt LiH: 9.9e-6 against a measured 1.8e-7 Hartree per cell)",
    "angular_momentum": "orbital shells up to f (l = 3, Cartesian or spherical) and auxiliary shells up to g; a g orbital shell or an h auxiliary shell is refused when the cell is built. Admitting f shells does not address linear dependence: rock-salt LiH on a 2x2x2 mesh is refused by the condition-number gate for cc-pVDZ, def2-TZVP and cc-pVTZ alike"
    });
    document
}

/// The way through a refusal or failure of a Gaussian periodic job, or
/// `None` when the job is not one.
#[allow(clippy::too_many_lines)] // One arm per refusal.
pub(crate) fn remediation(
    error: &QError,
    spec: &JobSpec,
) -> Option<Vec<qemicore_common::schema::remediation::Remediation>> {
    use qemicore_common::schema::remediation::{PatchOp, Remediation};
    if !requested(spec) {
        return None;
    }
    Some(match error {
        QError::Unsupported { what, .. } if what.starts_with("task.prop = ") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/task/prop", "energy")],
                "the energy per unit cell, the one property of the Gaussian periodic engine",
            )]
        }
        QError::Unsupported { what, .. } if what.starts_with("task.target") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::remove("/task/target")],
                "the energy at the pinned mesh and thresholds, with its convergence errors listed as omitted",
            )]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("a correlation-fitting auxiliary set") =>
        {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::add(
                    "/cell/gaussian/auxiliary",
                    crate::settings::JK_FITTING_SETS[0],
                )],
                "the Coulomb-and-exchange fitting set, which fits the mean field and is the set the MP2 energy is quoted for",
            )]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("functional ")
                || what.contains("kinetic-energy density")
                || what.contains("range-separated")
                || what.contains("nonlocal") =>
        {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::replace("/method/functional", "PBE")],
                "a semilocal functional the Gaussian periodic engine is validated for",
            )]
        }
        QError::Unsupported { what, .. }
            if what.starts_with("a metallic or nearly gapless state") =>
        {
            if level(spec) == Some(Level::Mp2) {
                vec![Remediation::alternative(
                    "UNSUPPORTED",
                    "run GTO-HF or GTO-DFT with smearing (cell.gaussian.occupations), or the plane-wave engine (method.method = \"PW-DFT\")",
                    "fractional occupations, which the periodic MP2 energy is not defined for",
                )]
            } else {
                vec![Remediation::patch(
                    "UNSUPPORTED",
                    vec![PatchOp::add(
                        "/cell/gaussian/occupations",
                        serde_json::json!({"kind": "fermi_dirac", "width_ha": 0.01}),
                    )],
                    "Fermi-Dirac occupations of width 0.01 Ha: a metal or small-gap state; the reported energy becomes the free energy",
                )]
            }
        }
        QError::Unsupported { what, .. } if what.starts_with("a band-energy record") => {
            vec![Remediation::patch(
                "UNSUPPORTED",
                vec![PatchOp::add("/cell/gaussian/eigenvalues", false)],
                "the same job without the per-k band energies; the energy and the gap are unchanged",
            )]
        }
        QError::ScfNoConvergence { .. } => {
            let cycles = spec
                .cell
                .as_ref()
                .and_then(|c| c.gaussian.as_ref())
                .and_then(|g| g.max_iterations)
                .unwrap_or(Settings::default().max_iterations);
            vec![
                Remediation::patch(
                    "SCF_NO_CONV",
                    vec![PatchOp::add(
                        "/cell/gaussian/max_iterations",
                        cycles.saturating_mul(2),
                    )],
                    "twice the Fock builds, for a cycle that was converging",
                )
                .closing_with("success, or SCF_NO_CONV if the limit is reached first"),
            ]
        }
        QError::MemoryExceeded {
            requested_bytes,
            available_bytes,
        } => {
            let raise_gib = requested_bytes
                .saturating_sub(*available_bytes)
                .div_ceil(1 << 30)
                .max(1);
            vec![Remediation::alternative(
                "MEM_EXCEEDED",
                &format!("raise --memory-gib by at least {raise_gib}, or use a coarser k-mesh"),
                "the fitted tensors grow as the square of the k-point count wherever exact exchange is read (Hartree-Fock, a hybrid, MP2) and linearly for a pure functional",
            )]
        }
        _ => Vec::new(),
    })
}
