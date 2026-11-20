//! `cell.spin = "noncollinear"`: the plane-wave ground state with
//! two-component spinor bands and a magnetisation vector
//! ([`qemicore_pw::noncollinear`]), and with `cell.spin_orbit = true` the
//! spin–orbit coupling of the bundled fully relativistic pseudopotentials
//! ([`library::FR_COLLECTION`]), loaded by the engine without being named.
//!
//! # What runs
//!
//! The energy (`task.prop = "energy"`) of an LDA or PBE ground state, from
//! the superposed atomic densities and the starting moment vector of every
//! atom (`cell.moments`, Bohr magnetons, all zero when absent). The result
//! is the ordinary plane-wave block — energies, k points with their spinor
//! levels (one electron per state), the history — with
//! `plane_wave.noncollinear`: the total moment vector, its length, `∫|m|`,
//! the moments of spheres around the atoms, the quantisation axis of a
//! collinear start, whether the run was held time-reversal invariant, and
//! which pseudopotential collection the engine loaded. The engine's
//! warnings (a Kramers pair split by the occupations, an SOC run whose
//! moments vanished) are the result's warnings.
//!
//! On the same ground state, with or without spin–orbit coupling:
//!
//! - `gradient`: the forces of `qemicore_pw::forces::run_noncollinear` and
//!   the stress of `qemicore_pw::stress::run_noncollinear`;
//! - `optimize`: the cell relaxation of the collinear job
//!   ([`super::relax::Spinor`]), with `noncollinear::run` cold at every trial
//!   structure on the plane-wave set of the driver's reference lattice;
//! - `bands`: the spinor bands of `qemicore_pw::bands::run_noncollinear`
//!   along the path, one channel, one electron per state.
//!
//! # What is refused
//!
//! By name, before anything runs: densities of states, phonons, DFPT, the
//! dielectric tensor, G0W0, downfolding and every other property — they take
//! a collinear ground state, which a spinor run does not produce — a target ladder,
//! a hybrid or meta-GGA functional, DFT+U, space-group reduction, slabs,
//! the materials budget (calibrated on the scalar-relativistic set) and the
//! collinear spin block beside this one; and `cell.moments` or
//! `cell.spin_orbit` without `cell.spin = "noncollinear"`.

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::{PlaneWaveResult, PlaneWaveSymmetry},
        materials::NoncollinearResult,
    },
};
use qemicore_pbc::{Crystal, pseudo::library};
use qemicore_pw::{
    noncollinear::{self, Ground, Options},
    scf::Spin,
};

use super::{Resolved, invalid, unsupported};

/// The written spelling of the spin treatment.
pub(crate) const NONCOLLINEAR: &str = "noncollinear";

/// Largest radius of the spheres the site moments are integrated over,
/// Bohr; smaller when the cell's lattice planes are closer.
pub(crate) const SITE_RADIUS: f64 = 2.0;

/// Whether a resolved job runs spinor bands.
pub(super) fn requested(resolved: &Resolved) -> bool {
    resolved.cell().spin.as_deref() == Some(NONCOLLINEAR)
}

fn subject(spin_orbit: bool) -> &'static str {
    if spin_orbit {
        "a non-collinear ground state with spin-orbit coupling (cell.spin = \"noncollinear\", cell.spin_orbit = true)"
    } else {
        "a non-collinear ground state (cell.spin = \"noncollinear\")"
    }
}

/// Refuse every property but the energy of a spinor run, from the request
/// alone, before the properties' own blocks are resolved.
///
/// # Errors
/// `UNSUPPORTED` naming the property.
pub(super) fn refuse_properties(spec: &qemicore_common::schema::job::JobSpec) -> Result<()> {
    let Some(cell) = spec.cell.as_ref() else {
        return Ok(());
    };
    if !cell
        .spin
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case(NONCOLLINEAR))
    {
        return Ok(());
    }
    let prop = spec.task.prop.as_str();
    if PROPERTIES.contains(&prop) {
        return Ok(());
    }
    Err(unsupported(
        &format!(
            "task.prop = {prop:?} on {} with the plane-wave engine",
            subject(cell.spin_orbit.unwrap_or(false))
        ),
        "densities of states, phonons, DFPT, the dielectric tensor, G0W0 and downfolding take a collinear ground state, which a spinor run does not produce; a non-collinear job computes the energy and the magnetisation, forces and stress (\"gradient\"), relaxations (\"optimize\") and spinor band structures (\"bands\")",
    ))
}

/// The properties of a spinor run.
pub(crate) const PROPERTIES: [&str; 4] = ["energy", "gradient", "optimize", "bands"];

/// Validate the spin members of the cell and write them one way.
///
/// # Errors
/// `INVALID_INPUT` naming a member read without the spinor run, an unknown
/// spelling or a non-finite moment; `UNSUPPORTED` naming what a spinor run
/// cannot be combined with.
pub(super) fn resolve(resolved: &mut Resolved) -> Result<()> {
    let cell = resolved.cell();
    let Some(name) = cell.spin.as_deref() else {
        for (member, present) in [
            ("moments", cell.moments.is_some()),
            ("spin_orbit", cell.spin_orbit.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &format!("cell.{member}"),
                    "read with cell.spin = \"noncollinear\" only; a collinear run takes cell.plane_wave.spin, and a member accepted and discarded is not offered",
                ));
            }
        }
        return Ok(());
    };
    if !name.eq_ignore_ascii_case(NONCOLLINEAR) {
        return Err(invalid(
            "cell.spin",
            &format!(
                "expected \"noncollinear\"; got {name:?}. An unpolarised or collinear run is spelled by cell.plane_wave.spin"
            ),
        ));
    }
    let spin_orbit = cell.spin_orbit.unwrap_or(false);
    let subject = subject(spin_orbit);
    if resolved.target.is_some() {
        return Err(unsupported(
            &format!("task.target on {subject}"),
            "the (cutoff, k-mesh) ladder runs collinear ground states; name the cutoff and the mesh",
        ));
    }
    let block = resolved.block();
    let functional = resolved.spec.method.functional.as_str();
    let what = if block.spin.is_some_and(|s| s.polarised) {
        Some("a collinear polarised spin block (cell.plane_wave.spin)")
    } else if super::resolve::is_hybrid(functional) {
        Some("a hybrid functional")
    } else if functional == super::resolve::SCAN {
        Some("a meta-GGA (SCAN)")
    } else if block.hubbard.as_ref().is_some_and(|h| !h.is_empty()) {
        Some("a Hubbard term")
    } else if block.symmetry == Some(PlaneWaveSymmetry::SpaceGroup) {
        Some("space-group reduction of the mesh (magnetic space groups are not implemented)")
    } else if cell
        .relax
        .as_ref()
        .is_some_and(|r| r.symmetry.as_deref() == Some("detect"))
    {
        Some(
            "a relaxation holding the structure's symmetry (cell.relax.symmetry = \"detect\"; magnetic space groups are not implemented)",
        )
    } else if cell.periodic != [true; 3] {
        Some("a slab")
    } else if cell.budget.is_some() {
        Some("the materials budget, calibrated on the scalar-relativistic set (cell.budget)")
    } else {
        None
    };
    if let Some(what) = what {
        return Err(unsupported(
            &format!("{subject} with {what}"),
            "a spinor run takes an LDA or PBE functional on a bulk cell with the full mesh (time reversal is not used either), without DFT+U; drop the member",
        ));
    }
    if let Some(moments) = &cell.moments
        && moments.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(invalid(
            "cell.moments",
            "one finite Cartesian vector per atom in site order, Bohr magnetons",
        ));
    }
    let moments = cell.moments.clone();
    let written = resolved
        .spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell");
    written.spin = Some(NONCOLLINEAR.into());
    written.spin_orbit = Some(spin_orbit);
    written.moments = moments;
    resolved.settings.spin = Spin::NonCollinear;
    Ok(())
}

/// The starting moments of the structure: as given, or all zero.
///
/// # Errors
/// `INVALID_INPUT` for a list that is not one vector per site.
pub(super) fn options(resolved: &Resolved, crystal: &Crystal) -> Result<Options> {
    let atoms = crystal.sites().len();
    let cell = resolved.cell();
    let moments = cell
        .moments
        .clone()
        .unwrap_or_else(|| vec![[0.0; 3]; atoms]);
    if moments.len() != atoms {
        return Err(invalid(
            "cell.moments",
            &format!(
                "{} vectors for a cell of {atoms} atoms; give one per atom in site order",
                moments.len()
            ),
        ));
    }
    Ok(Options {
        initial_moments: moments,
        spin_orbit: cell.spin_orbit.unwrap_or(false),
    })
}

/// Run the spinor ground state.
///
/// # Errors
/// Everything `noncollinear::run` refuses, verbatim, and cancellation.
pub(super) fn run(ctx: &Ctx, crystal: &Crystal, resolved: &Resolved) -> Result<Ground> {
    let options = options(resolved, crystal)?;
    noncollinear::run(
        ctx,
        crystal,
        resolved.functional.as_ref(),
        &resolved.settings,
        &options,
    )
}

/// Relax a spinor job's cell and atoms: the collinear relaxation's driver
/// with `noncollinear::run` cold at every trial.
///
/// # Errors
/// As [`super::relax::relax_with`].
pub(super) fn relax(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
) -> Result<super::relax::Outcome<Ground>> {
    let engine = super::relax::Spinor {
        functional: resolved.functional.as_ref(),
        options: options(resolved, crystal)?,
    };
    super::relax::relax_with(ctx, crystal, resolved, &engine)
}

/// The radius of the site spheres: [`SITE_RADIUS`], or 45% of the closest
/// spacing of the cell's lattice planes when that is smaller.
fn site_radius(crystal: &Crystal) -> f64 {
    let spacing = crystal
        .lattice()
        .reciprocal_vectors()
        .iter()
        .map(|b| std::f64::consts::TAU / (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt())
        .fold(f64::INFINITY, f64::min);
    SITE_RADIUS.min(0.45 * spacing)
}

/// The spin record of a spinor ground state, and its plane-wave block.
///
/// # Errors
/// The engine's refusal of the site spheres.
pub(super) fn record(
    ground: &Ground,
    resolved: &Resolved,
    crystal: &Crystal,
) -> Result<PlaneWaveResult> {
    let mut block = super::report::spinor_block(ground, resolved);
    let radius = site_radius(crystal);
    let m = ground.magnetisation;
    block.noncollinear = Some(NoncollinearResult {
        spin_orbit: ground.options().spin_orbit,
        collection: if ground.options().spin_orbit {
            library::FR_COLLECTION
        } else {
            library::COLLECTION
        }
        .into(),
        initial_moments: ground.options().initial_moments.clone(),
        magnetisation: m,
        magnitude: (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt(),
        absolute_magnetisation: ground.absolute_magnetisation,
        site_moments: ground.site_moments(radius)?,
        site_radius_bohr: radius,
        quantisation_axis: ground.quantisation_axis,
        time_reversal_invariant: ground.time_reversal_invariant(),
    });
    Ok(block)
}
