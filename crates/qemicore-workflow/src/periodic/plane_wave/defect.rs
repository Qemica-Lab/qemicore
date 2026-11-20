//! `task.prop = "qdet"` on a plane-wave cell: quantum defect embedding of
//! one point defect ([`qemicore_embed::qdet_pw`]). **Research track**,
//! labelled so in the capabilities and the result.
//!
//! The job's cell is the primitive cell. `cell.qdet.defect` names a vacancy
//! or a substitution of one of its sites and the repetitions of the
//! supercell that holds it ([`qdet_pw::supercell`]); the supercell's
//! Kohn–Sham ground state is computed at Γ with the job's
//! `cell.plane_wave` controls (cutoff, bands, tolerances, mixing) and the
//! defect's charge on a uniform background; the defect orbitals are those
//! whose mean localisation factor in the sphere of `radius_bohr` reaches
//! `threshold`; and the bare and (by default) constrained-RPA screened
//! effective Hamiltonians over them are solved for their lowest `states`
//! ([`qdet_pw::from_ground`]). The solver step is always routed through the
//! registry of [`crate::solver_choice`] — exact diagonalisation and the
//! quantum Krylov solver — under the verdict `cell.qdet.solver` names, and
//! each selection is recorded.
//!
//! Three opt-in members go to [`qdet_pw::Options`], each absent from the
//! canonical document unless it changes the calculation:
//! `cell.qdet.double_counting = "exact_g0w0"` (the exact double counting at
//! the G₀W₀ level for the screened Hamiltonian; `plane_wave.qdet.screened
//! .exact`), `cell.qdet.head = "screened"` (the long-wavelength head of the
//! screened interaction; `plane_wave.qdet.head`) and `cell.qdet.spin_flips`
//! (the sectors `S_z = 1, …`; `spin_sectors` of each solved Hamiltonian).
//!
//! The plane-wave block of the result is the supercell's ground state, and
//! `energy.total` its total energy; `plane_wave.qdet` holds the defect.
//!
//! # What is refused
//!
//! By name, before anything runs: a k mesh other than Γ alone
//! (`cell.plane_wave.kmesh.divisions = [1, 1, 1]`, Γ-centred, unshifted —
//! the supercell is sampled at Γ; enlarge it instead), a spin-polarised,
//! non-collinear or smeared reference, DFT+U, a slab, a meta-GGA or hybrid
//! functional, a plane-wave charge other than the defect's, a ladder target,
//! `cell.budget`, and `cell.qdet` on any other property. The library's own
//! refusals — an open-shell defect (odd electron count), a selection that
//! leaves no active orbital, a supercell above its atom ceiling — come back
//! verbatim on a failed result. The exact double counting with any
//! screening but `"crpa"` and a screened head with the bare interaction are
//! refused by member before anything runs; more spin flips than the active
//! space the run finds can hold are the library's refusal, named
//! `cell.qdet.spin_flips`.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        cell::PlaneWaveSmearing,
        quantum_solvers::{
            CellQdetSpec, PlaneWaveQdet, QdetDefectSpec, QdetExactDoubleCounting,
            QdetQuasiparticle, QdetScreenedHead, QdetSolved, QdetSpinSector, QdetState,
            SolverErrorTerm,
        },
    },
    units::HARTREE_PER_EV,
};
use qemicore_embed::qdet::{DoubleCounting, ExactDoubleCounting, Screening, Solved, State};
use qemicore_embed::qdet_pw::{
    self, Defect, DefectCell, DefectKind, Head, Options, ScreenedHead, Settings, Step,
};
use qemicore_pbc::Crystal;
use qemicore_pw::scf::{self, Ground};
use qemicore_pw::species::Species;
use qemicore_wannier::active_ed::ExactDiagonalisation;

use super::{Resolved, invalid, unsupported};

/// The property name.
pub(crate) const PROPERTY: &str = "qdet";

/// The spellings of `cell.qdet.screening`.
pub(crate) const SCREENINGS: [(&str, Screening); 3] = [
    ("bare", Screening::Bare),
    ("crpa", Screening::Crpa),
    ("rpa", Screening::Rpa),
];

/// The spellings of `cell.qdet.double_counting`.
pub(crate) const DOUBLE_COUNTINGS: [(&str, DoubleCounting); 2] = [
    ("hartree_fock", DoubleCounting::HartreeFock),
    ("exact_g0w0", DoubleCounting::ExactG0W0),
];

/// The spellings of `cell.qdet.head`.
pub(crate) const HEADS: [(&str, Head); 2] = [("bare", Head::Bare), ("screened", Head::Screened)];

/// `cell.qdet.double_counting`, `head` and `spin_flips` as the library's
/// options, with the two refusals that need no ground state.
fn options(block: &CellQdetSpec, screening: &str) -> Result<Options> {
    let mut options = Options::default();
    if let Some(name) = block.double_counting.as_deref() {
        options.double_counting = DOUBLE_COUNTINGS
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
            .map(|(_, choice)| *choice)
            .ok_or_else(|| {
                invalid(
                    "cell.qdet.double_counting",
                    &format!("expected one of \"hartree_fock\", \"exact_g0w0\"; got {name:?}"),
                )
            })?;
    }
    if let Some(name) = block.head.as_deref() {
        options.head = HEADS
            .iter()
            .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
            .map(|(_, choice)| *choice)
            .ok_or_else(|| {
                invalid(
                    "cell.qdet.head",
                    &format!("expected one of \"bare\", \"screened\"; got {name:?}"),
                )
            })?;
    }
    options.spin_flips = block.spin_flips.unwrap_or(0);
    if options.double_counting == DoubleCounting::ExactG0W0 && screening != "crpa" {
        return Err(invalid(
            "cell.qdet.double_counting",
            &format!(
                "the exact double counting at the G0W0 level is defined for the constrained-RPA interaction: it needs cell.qdet.screening = \"crpa\" (the default); got {screening:?}. The bare interaction has no screening to be consistent with and the full RPA counts the active space's own twice"
            ),
        ));
    }
    if options.head == Head::Screened && screening == "bare" {
        return Err(invalid(
            "cell.qdet.head",
            "a screened long-wavelength head needs a screened interaction: cell.qdet.screening = \"crpa\" or \"rpa\"; with \"bare\" there is nothing to screen it with",
        ));
    }
    Ok(options)
}

/// The spelling of a non-default choice, for the canonical document.
fn written(options: &Options) -> (Option<String>, Option<String>, Option<usize>) {
    (
        (options.double_counting == DoubleCounting::ExactG0W0).then(|| "exact_g0w0".to_owned()),
        (options.head == Head::Screened).then(|| "screened".to_owned()),
        (options.spin_flips > 0).then_some(options.spin_flips),
    )
}

/// Whether the job is a defect job.
pub(crate) fn requested(resolved: &Resolved) -> bool {
    resolved.spec.task.prop == PROPERTY
}

/// Validate `cell.qdet` against the property and the plane-wave controls,
/// write it one way, and put the defect's charge on the engine settings.
///
/// # Errors
/// `INVALID_INPUT` naming the member; `UNSUPPORTED` naming what the defect
/// pipeline cannot start from.
#[allow(clippy::too_many_lines)] // One paragraph per member of the block.
pub(super) fn resolve(resolved: &mut Resolved) -> Result<()> {
    let prop = resolved.spec.task.prop.clone();
    let cell = resolved.cell();
    let block = match (&cell.qdet, prop == PROPERTY) {
        (Some(_), false) => {
            return Err(invalid(
                "cell.qdet",
                &format!(
                    "read only by task.prop = \"{PROPERTY}\" of a plane-wave cell job; on this job it would be accepted and discarded"
                ),
            ));
        }
        (None, true) => {
            return Err(invalid(
                "cell.qdet",
                "task.prop = \"qdet\" on a plane-wave cell needs cell.qdet with the defect: its kind (\"vacancy\" or \"substitution\" with the substituent), site and supercell",
            ));
        }
        (None, false) => return Ok(()),
        (Some(block), true) => (**block).clone(),
    };
    let plane_wave = resolved.block();
    let functional = resolved.spec.method.functional.as_str();
    let mesh = plane_wave.kmesh;
    let what = if cell.spin.is_some() {
        Some("a non-collinear ground state (cell.spin)")
    } else if plane_wave.spin.is_some_and(|s| s.polarised) {
        Some("a spin-polarised ground state")
    } else if plane_wave
        .occupations
        .is_some_and(|o| o.kind != PlaneWaveSmearing::Fixed)
    {
        Some("smeared occupations")
    } else if plane_wave.hubbard.as_ref().is_some_and(|h| !h.is_empty()) {
        Some("a Hubbard term")
    } else if cell.periodic != [true; 3] {
        Some("a slab")
    } else if functional == super::resolve::SCAN {
        Some("a meta-GGA (SCAN) reference")
    } else if super::resolve::is_hybrid(functional) {
        Some("a hybrid reference")
    } else if cell.budget.is_some() {
        Some("cell.budget")
    } else if resolved.target.is_some() {
        Some("a ladder target (task.target)")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(unsupported(
            &format!(
                "quantum defect embedding (task.prop = \"qdet\") with {what} on the plane-wave engine"
            ),
            "the defect pipeline starts from an unpolarised LDA or PBE ground state of a bulk supercell at Γ with fixed occupations and without DFT+U",
        ));
    }
    // One division along each axis is Γ under either centering; a half
    // shift is not.
    if mesh.divisions != [1; 3] || mesh.half_shift.is_some_and(|s| s != [false; 3]) {
        return Err(unsupported(
            &format!(
                "quantum defect embedding with the k mesh {:?} (cell.plane_wave.kmesh)",
                mesh.divisions
            ),
            "the defect supercell is sampled at Γ only: give cell.plane_wave.kmesh.divisions = [1, 1, 1], unshifted, and enlarge cell.qdet.defect.supercell instead",
        ));
    }
    let defect = &block.defect;
    if defect.supercell.contains(&0) {
        return Err(invalid(
            "cell.qdet.defect.supercell",
            "every repetition must be at least one",
        ));
    }
    let kind = defect.kind.trim().to_ascii_lowercase();
    match (kind.as_str(), defect.substituent) {
        ("vacancy", None) => {}
        ("vacancy", Some(_)) => {
            return Err(invalid(
                "cell.qdet.defect.substituent",
                "a vacancy removes the atom and has no substituent; it would be accepted and discarded",
            ));
        }
        ("substitution", Some(z)) if (1..=118).contains(&z) => {}
        ("substitution", Some(z)) => {
            return Err(invalid(
                "cell.qdet.defect.substituent",
                &format!("an atomic number between 1 and 118; got {z}"),
            ));
        }
        ("substitution", None) => {
            return Err(invalid(
                "cell.qdet.defect.substituent",
                "a substitution needs the substituent's atomic number",
            ));
        }
        (other, _) => {
            return Err(invalid(
                "cell.qdet.defect.kind",
                &format!("expected \"vacancy\" or \"substitution\"; got {other:?}"),
            ));
        }
    }
    let charge = defect.charge.unwrap_or(0);
    let given = plane_wave.charge.unwrap_or(0.0);
    if given != 0.0 && given.to_bits() != f64::from(charge).to_bits() {
        return Err(invalid(
            "cell.plane_wave.charge",
            &format!(
                "the supercell's charge is the defect's, cell.qdet.defect.charge = {charge}; a different plane-wave charge {given} would be overridden. Leave cell.plane_wave.charge out"
            ),
        ));
    }
    let defaults = Settings::new(plane_wave.cutoff_ha);
    let radius = block.radius_bohr.unwrap_or(defaults.radius);
    if !(radius.is_finite() && radius > 0.0) {
        return Err(invalid(
            "cell.qdet.radius_bohr",
            "a positive finite radius in Bohr",
        ));
    }
    let threshold = block.threshold.unwrap_or(defaults.threshold);
    if !(threshold > 0.0 && threshold <= 1.0) {
        return Err(invalid(
            "cell.qdet.threshold",
            "a localisation threshold in (0, 1]",
        ));
    }
    let screening = spelling(block.screening.as_deref(), "crpa")?;
    let states = block.states.unwrap_or(defaults.states);
    if states == 0 {
        return Err(invalid("cell.qdet.states", "at least one state"));
    }
    let solver = block.solver.clone().unwrap_or_else(|| "auto".into());
    crate::solver_choice::verdict(Some(&solver), "cell.qdet.solver")?;
    // Written only when they change the calculation: a job that names none,
    // or the defaults, keeps the identity it had before the members existed.
    let (double_counting, head, spin_flips) = written(&options(&block, screening)?);
    resolved.settings.charge = f64::from(charge);
    resolved
        .spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell")
        .qdet = Some(Box::new(CellQdetSpec {
        defect: QdetDefectSpec {
            kind,
            substituent: defect.substituent,
            site: defect.site,
            supercell: defect.supercell,
            charge: Some(charge),
        },
        radius_bohr: Some(radius),
        threshold: Some(threshold),
        screening: Some(screening.into()),
        states: Some(states),
        solver: Some(solver),
        double_counting,
        head,
        spin_flips,
    }));
    Ok(())
}

fn spelling(given: Option<&str>, default: &'static str) -> Result<&'static str> {
    let name = given.unwrap_or(default);
    SCREENINGS
        .iter()
        .find(|(spelling, _)| spelling.eq_ignore_ascii_case(name.trim()))
        .map(|(spelling, _)| *spelling)
        .ok_or_else(|| {
            invalid(
                "cell.qdet.screening",
                &format!("expected one of \"bare\", \"crpa\", \"rpa\"; got {name:?}"),
            )
        })
}

fn block(resolved: &Resolved) -> Result<&CellQdetSpec> {
    resolved
        .cell()
        .qdet
        .as_deref()
        .ok_or_else(|| QError::Internal {
            location: "plane_wave::defect".into(),
            message: "a defect job reached its stage without cell.qdet".into(),
        })
}

fn defect(spec: &QdetDefectSpec) -> Defect {
    Defect {
        kind: match spec.substituent {
            Some(z) if spec.kind == "substitution" => DefectKind::Substitution { z },
            _ => DefectKind::Vacancy,
        },
        site: spec.site,
        supercell: spec.supercell,
        charge: spec.charge.unwrap_or(0),
    }
}

/// The supercell of the job's cell holding the defect.
///
/// # Errors
/// What [`qdet_pw::supercell`] refuses. The electron count follows the job's
/// pseudopotential table (`cell.plane_wave.pseudopotentials`): the library
/// counts the standard set's valence.
pub(super) fn supercell(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<DefectCell> {
    let mut cell = qdet_pw::supercell(ctx, crystal, &defect(&block(resolved)?.defect))?;
    let table = resolved.settings.pseudopotentials;
    if !table.is_standard() {
        let mut valence = 0.0;
        for site in cell.crystal.sites() {
            valence += Species::selected(ctx, site.z, table.get(site.z))?.z_valence;
        }
        cell.electrons = valence - f64::from(cell.defect.charge);
    }
    Ok(cell)
}

fn screening_name(screening: Screening) -> &'static str {
    SCREENINGS
        .iter()
        .find(|(_, s)| *s == screening)
        .map_or("crpa", |(name, _)| name)
}

fn terms(list: &[qemicore_embed::lattice::ErrorTerm]) -> Vec<SolverErrorTerm> {
    list.iter().map(crate::lattice_model::solver_term).collect()
}

fn states(list: &[State]) -> Vec<QdetState> {
    list.iter()
        .map(|s| QdetState {
            energy_ha: s.energy,
            excitation_ha: s.excitation,
            excitation_ev: s.excitation / HARTREE_PER_EV,
            spin_squared: s.spin_squared,
            multiplicity: s.multiplicity,
        })
        .collect()
}

fn rows(m: &qemicore_tensor::dense::Matrix<f64>) -> Vec<Vec<f64>> {
    (0..m.rows())
        .map(|i| (0..m.cols()).map(|j| m.get(i, j)).collect())
        .collect()
}

fn exact(found: &ExactDoubleCounting) -> QdetExactDoubleCounting {
    QdetExactDoubleCounting {
        quasiparticles: found
            .quasiparticles
            .iter()
            .map(|q| QdetQuasiparticle {
                orbital: q.orbital,
                reference_ha: q.reference,
                exchange_ha: q.exchange,
                potential_ha: q.potential,
                correlation_ha: q.correlation,
                energy_ha: q.energy,
                weight: q.renormalisation,
            })
            .collect(),
        smallest_weight: found.smallest_weight(),
        pole_distance_ha: found.pole_distance,
        lowest_excitation_ha: found.lowest_excitation,
        transitions: found.transitions,
        hartree_fock_difference_ha: found.hartree_fock_difference,
        potential_ha: rows(&found.potential),
        hartree_ha: rows(&found.hartree),
        exchange_ha: rows(&found.exchange),
        correlation_ha: rows(&found.correlation),
    }
}

fn head(found: &ScreenedHead) -> QdetScreenedHead {
    QdetScreenedHead {
        tensor: found.tensor,
        without_local_fields: found.without_local_fields,
        principal: found.principal,
        xi_ha: found.bare,
        xi_screened_ha: found.screened,
        cutoff_ha: found.cutoff,
        transitions: found.transitions,
    }
}

fn solved(found: &Solved) -> QdetSolved {
    QdetSolved {
        screening: screening_name(found.screening).into(),
        solver: found.solver.label(),
        states: states(&found.states),
        solver_errors: terms(&found.solver_errors),
        double_counting: (found.double_counting == DoubleCounting::ExactG0W0)
            .then(|| "exact_g0w0".to_owned()),
        exact: found.exact.as_ref().map(exact),
        spin_sectors: found
            .spin_sectors
            .iter()
            .map(|sector| QdetSpinSector {
                alpha: sector.alpha,
                beta: sector.beta,
                solver: sector.solver.label(),
                states: states(&sector.states),
                solver_errors: terms(&sector.solver_errors),
            })
            .collect(),
    }
}

/// The supercell's ground state at Γ and the defect embedding on it.
///
/// # Errors
/// What the plane-wave cycle and [`qdet_pw::from_ground`] refuse, verbatim;
/// an unconverged ground state is the library's refusal.
pub(super) fn run(
    ctx: &Ctx,
    cell: &DefectCell,
    resolved: &Resolved,
) -> Result<(Ground, PlaneWaveQdet)> {
    let request = block(resolved)?;
    let ground = scf::run(
        ctx,
        &cell.crystal,
        resolved.functional.as_ref(),
        &resolved.settings,
    )?;
    let screening = SCREENINGS
        .iter()
        .find(|(name, _)| Some(*name) == request.screening.as_deref())
        .map_or(Screening::Crpa, |(_, s)| *s);
    let settings = Settings {
        scf: resolved.settings,
        radius: request.radius_bohr.unwrap_or(3.0),
        threshold: request.threshold.unwrap_or(0.5),
        screening,
        states: request.states.unwrap_or(4),
    };
    let classical = ExactDiagonalisation::default();
    let registry = crate::solver_choice::registry(&classical)?;
    let verdict = crate::solver_choice::verdict(request.solver.as_deref(), "cell.qdet.solver")?;
    // The defaults are `qdet_pw::from_ground`, to the bit.
    let options = options(request, request.screening.as_deref().unwrap_or("crpa"))?;
    let found = qdet_pw::from_ground_with(
        ctx,
        cell,
        &ground,
        &settings,
        &options,
        Step::Routed {
            registry: &registry,
            verdict: &verdict,
        },
    )
    .map_err(|error| match error {
        // The one refusal that needs the active space the run finds.
        QError::InvalidInput { field, message } if field == "embed.qdet.spin_flips" => {
            invalid("cell.qdet.spin_flips", &message)
        }
        other => other,
    })?;
    let block = PlaneWaveQdet {
        track: "research".into(),
        library: if options == Options::default() {
            "qemicore_embed::qdet_pw::{supercell, from_ground}"
        } else {
            "qemicore_embed::qdet_pw::{supercell, from_ground_with}"
        }
        .into(),
        kind: request.defect.kind.clone(),
        substituent: request.defect.substituent,
        host: cell.host,
        site: request.defect.site,
        supercell: request.defect.supercell,
        atoms: found.atoms,
        charge: found.charge,
        centre_bohr: found.centre,
        total_energy_ha: found.total_energy,
        levels_ha: found.levels.clone(),
        occupied: found.occupied,
        localisation: found.localisation.clone(),
        participation: found.participation.clone(),
        groups: found.groups.iter().map(|g| [g.start, g.end]).collect(),
        active: found.active.clone(),
        active_electrons: found.electrons,
        radius_bohr: settings.radius,
        threshold: settings.threshold,
        bare: solved(&found.bare),
        screened: found.screened.as_ref().map(solved),
        head: found.head.as_ref().map(head),
        screening_transitions: found.screening_transitions,
        choices: found
            .choices
            .iter()
            .map(qemicore_wannier::solver::Choice::summary)
            .collect(),
        errors: terms(&found.errors),
    };
    Ok((ground, block))
}

/// What the capabilities document says of the defect job.
pub(super) fn capabilities() -> serde_json::Value {
    let defaults = Settings::new(1.0);
    serde_json::json!({
        "track": "research",
        "request": "task.prop = \"qdet\" on a plane-wave cell with cell.qdet = {defect = {kind = \"vacancy\" | \"substitution\", substituent = Z (a substitution), site, supercell = [n1, n2, n3], charge}, radius_bohr, threshold, screening = \"bare\" | \"crpa\" | \"rpa\", states, solver = \"auto\" | \"classical\" | \"quantum\", double_counting = \"hartree_fock\" | \"exact_g0w0\", head = \"bare\" | \"screened\", spin_flips}; the reference reads cell.plane_wave (cutoff, extra_bands, tolerances) at kmesh [1, 1, 1]",
        "defaults": {
            "charge": 0,
            "radius_bohr": defaults.radius,
            "threshold": defaults.threshold,
            "screening": screening_name(defaults.screening),
            "states": defaults.states,
            "solver": "auto",
            "double_counting": "hartree_fock",
            "head": "bare",
            "spin_flips": 0
        },
        "options": {
            "double_counting": "exact_g0w0 (needs screening = crpa): the exact double counting at the G0W0 level for the screened effective Hamiltonian, the self-energy a closed-form RPA pole sum over the computed bands (not a contour deformation), static at the quasiparticle energies; plane_wave.qdet.screened.exact carries the quasiparticles, their weights and the nearest pole. The bare Hamiltonian keeps the Hartree-Fock form",
            "head": "screened (needs screening = crpa or rpa): the G = 0 term of the screened interaction becomes the Madelung constant of 4π/(q·ε·q); plane_wave.qdet.head carries the tensor, ξ and ξ_ε. The convention is this repository's own",
            "spin_flips": "k adds the sectors S_z = 1, …, k of both Hamiltonians (spin_sectors, each state with ⟨S²⟩); more than the active space can hold is refused by the run as cell.qdet.spin_flips",
            "written_back": "each only when it differs from its default",
            "validation": "no real defect and no published QDET number has been reproduced; a spin-polarised ground state remains refused"
        },
        "max_supercell_atoms": qdet_pw::MAX_SUPERCELL_ATOMS,
        "engine_call": "qemicore_embed::qdet_pw::supercell, qemicore_pw::scf::run at Γ, qemicore_embed::qdet_pw::from_ground with Step::Routed over the registry of exact diagonalisation and the quantum Krylov solver",
        "solver": crate::solver_choice::capabilities(),
        "result": "the supercell's plane-wave block and energy; plane_wave.qdet: the defect, the Kohn-Sham levels at Γ, the localisation and participation of every orbital, the degenerate groups, the active space, the bare and screened states (energy, excitation in Ha and eV, ⟨S²⟩, multiplicity) with each solver's terms, the registry's choices and the pipeline's terms",
        "refused": "a k mesh other than Γ alone, spin-polarised, non-collinear and smeared references, DFT+U, slabs, SCAN and hybrid references, a plane-wave charge other than the defect's, task.target, cell.budget; open-shell defects (an odd electron count) by the library; cell.qdet on any other property"
    })
}
