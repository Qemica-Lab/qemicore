//! `task.prop = "dielectric"`: the static macroscopic dielectric tensor of a
//! bulk insulator, through `qemicore-wannier` and nothing else.
//!
//! ```text
//! ground state ─ bloch::run ─▶ states on the Γ-centred mesh, occupied and empty
//!    ├─ head::run (pseudopotential velocity) ─▶ head Π and wings b_G at q → 0
//!    └─ polarisation::run ───────────────────▶ the body P_GG'(q = 0)
//! crpa::macroscopic_dielectric ─▶ ε with local fields, 1 − 4πΠ without
//! ```
//!
//! # Level of theory
//!
//! The independent-particle (Kohn–Sham) polarisation, unconstrained — no
//! target bands, every transition between an occupied and an empty state of
//! the sum — in the random-phase approximation: the Hartree response only,
//! **no exchange–correlation kernel**, static, with the limit `q → 0` taken by
//! k·p perturbation theory with the commutator of the nonlocal
//! pseudopotential in the velocity. With local fields the tensor is
//! `ε_ab = δ_ab − 4πΠ_ab − Re(U_a† B⁻¹ U_b)`; without them it is `1 − 4πΠ`.
//! These are the numbers of `qemicore_wannier::head` and
//! `qemicore_wannier::crpa::macroscopic_dielectric`, unchanged.
//!
//! # Sampling
//!
//! Three controls set it, each optional in `cell.dielectric` and written into
//! the canonical document only when given:
//!
//! - `mesh`: the Γ-centred mesh of the non-self-consistent Bloch states;
//!   default the ground state's `cell.plane_wave.kmesh.divisions`;
//! - `bands`: occupied and empty bands in the sum; default
//!   [`DEFAULT_BAND_FACTOR`] times the filled bands. One band more is solved,
//!   and a sum whose last band is degenerate (to [`DEGENERACY`]) with the
//!   next at any mesh point is refused: half a multiplet breaks the
//!   crystal's symmetry;
//! - `cutoff_ha`: the dielectric cutoff of the local fields; default
//!   [`DEFAULT_CUTOFF_FRACTION`] of the wavefunction cutoff.
//!
//! A coarse Γ-centred mesh overestimates the constant badly (silicon at
//! 5 Ha on a `2³` mesh with 8 bands gives 43.3 with local fields and 45.3
//! without, against converged RPA values near 12 to 14), and the band
//! and cutoff sums are not extrapolated. Nothing here measures convergence,
//! so every result carries the warning [`CONVERGENCE_WARNING`] and states
//! it in its `convergence` member.
//!
//! # What is refused
//!
//! By name, from the document alone: a slab, a spin-polarised ground state,
//! DFT+U, a meta-GGA (SCAN) ground state — which `qemicore_wannier::bloch`
//! cannot carry into its non-self-consistent Hamiltonian — and smearing,
//! because the polarisation is that of an insulator with occupations of zero
//! or one. The library refuses, verbatim on a failed result, a metal (a
//! partially filled band or a gap below its floor), a dielectric matrix over
//! its ceiling, a cutoff the grid cannot resolve and a principal value below
//! one.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::cell::{CellDielectricSpec, DielectricMethod, DielectricResult, PlaneWaveSmearing},
};
use qemicore_pw::scf::Ground;
use qemicore_wannier::{
    bloch, crpa,
    head::{self, Velocities},
    polarisation::{self, Elements},
};

use super::{Resolved, invalid, unsupported};

/// The property name.
pub(crate) const PROPERTY: &str = "dielectric";
/// Default bands in the sum, as a multiple of the filled bands.
pub(crate) const DEFAULT_BAND_FACTOR: usize = 2;
/// Default dielectric cutoff, as a fraction of the wavefunction cutoff.
pub(crate) const DEFAULT_CUTOFF_FRACTION: f64 = 0.25;
/// Two eigenvalues closer than this, in Hartree, belong to one multiplet.
pub(crate) const DEGENERACY: f64 = 1e-5;
/// Warning code raised on every dielectric result.
pub(crate) const CONVERGENCE_WARNING: &str = "DIELECTRIC_NOT_CONVERGED";
/// The level of theory every result states.
pub(crate) const THEORY: &str = "Static macroscopic dielectric tensor in the random-phase approximation without an exchange–correlation kernel: the independent-particle Kohn–Sham polarisation, unconstrained, with the limit q → 0 by k·p perturbation theory (the nonlocal pseudopotential commutator in the velocity) and the local fields of the dielectric cutoff";
/// What every result says of its convergence.
pub(crate) const CONVERGENCE: &str = "not converged in the k mesh, the bands or the dielectric cutoff unless these inputs are: nothing here measures or extrapolates any of them, and a coarse Γ-centred mesh overestimates the constant (silicon at 5 Ha on a 2×2×2 mesh with 8 bands gives 43.3, against converged RPA values near 12 to 14). Converge it by repeating the job with a denser cell.dielectric.mesh, more bands and a higher cutoff_ha";

/// The sampling of one dielectric job, defaults applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Sampling {
    /// Divisions of the Γ-centred mesh.
    pub mesh: [usize; 3],
    /// Bands in the sum.
    pub bands: usize,
    /// Dielectric cutoff in Hartree.
    pub cutoff: f64,
}

/// Filled bands of an unpolarised insulator with `electrons` per cell.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a positive electron count bounded by the valence charge of the cell"
)]
pub(super) fn filled(electrons: f64) -> usize {
    (0.5 * electrons).round().max(1.0) as usize
}

/// Whether a resolved dielectric job is the DFPT response rather than the
/// random-phase tensor.
pub(super) fn uses_dfpt(resolved: &Resolved) -> bool {
    resolved.cell().dielectric.and_then(|d| d.method) == Some(DielectricMethod::Dfpt)
}

/// The sampling of a resolved dielectric job of `electrons` per cell.
pub(super) fn sampling(resolved: &Resolved, electrons: f64) -> Sampling {
    let block = resolved.cell().dielectric.unwrap_or(CellDielectricSpec {
        mesh: None,
        bands: None,
        cutoff_ha: None,
        method: None,
    });
    let plane_wave = resolved.block();
    Sampling {
        mesh: block
            .mesh
            .unwrap_or(plane_wave.kmesh.divisions)
            .map(|n| n as usize),
        bands: block
            .bands
            .map_or(DEFAULT_BAND_FACTOR * filled(electrons), |n| n as usize),
        cutoff: block
            .cutoff_ha
            .unwrap_or(DEFAULT_CUTOFF_FRACTION * plane_wave.cutoff_ha),
    }
}

/// Validate `cell.dielectric` against the property and the plane-wave
/// controls, and write its canonical spelling: the members given, and no
/// block when none is.
///
/// # Errors
/// `INVALID_INPUT` naming the member; `UNSUPPORTED` for a slab, a
/// spin-polarised ground state, DFT+U, SCAN and smearing.
pub(super) fn resolve(resolved: &mut Resolved) -> Result<()> {
    let prop = resolved.spec.task.prop.clone();
    let cell = resolved.cell();
    if prop != PROPERTY {
        if cell.dielectric.is_some() {
            return Err(invalid(
                "cell.dielectric",
                &format!(
                    "read only by task.prop = \"{PROPERTY}\" of a plane-wave cell job; on this job it would be accepted and discarded"
                ),
            ));
        }
        return Ok(());
    }
    if cell.dielectric.and_then(|d| d.method) == Some(DielectricMethod::Dfpt) {
        let given = cell.dielectric.unwrap_or_default();
        for (member, present) in [
            ("mesh", given.mesh.is_some()),
            ("bands", given.bands.is_some()),
            ("cutoff_ha", given.cutoff_ha.is_some()),
        ] {
            if present {
                return Err(invalid(
                    &format!("cell.dielectric.{member}"),
                    "a control of the random-phase tensor; the DFPT response (method = \"dfpt\") runs on the ground state's own mesh, occupied bands and cutoff. Remove it",
                ));
            }
        }
        super::dfpt::admit(resolved, "the dielectric tensor")?;
        resolved
            .spec
            .cell
            .as_mut()
            .expect("a resolved plane-wave job has a cell")
            .dielectric = Some(CellDielectricSpec {
            method: Some(DielectricMethod::Dfpt),
            ..CellDielectricSpec::default()
        });
        return Ok(());
    }
    let plane_wave = resolved.block();
    let periodic = cell.periodic == [true; 3];
    let polarised = plane_wave.spin.is_some_and(|s| s.polarised);
    let hubbard = plane_wave.hubbard.as_ref().is_some_and(|h| !h.is_empty());
    let meta = resolved.spec.method.functional == super::resolve::SCAN;
    let smeared = plane_wave
        .occupations
        .is_some_and(|o| o.kind != PlaneWaveSmearing::Fixed);
    if !periodic || polarised || hubbard || meta || smeared {
        let what = if !periodic {
            "a slab"
        } else if polarised {
            "a spin-polarised ground state"
        } else if hubbard {
            "a ground state with a Hubbard term"
        } else if meta {
            "a meta-GGA (SCAN) ground state"
        } else {
            "a smeared ground state"
        };
        return Err(unsupported(
            &format!("task.prop = \"{PROPERTY}\" on {what} with the plane-wave engine"),
            "the macroscopic dielectric tensor is computed for a bulk insulator: an unpolarised LDA or PBE ground state with fixed occupations and without DFT+U",
        ));
    }
    // The random-phase tensor is the default: `method = "rpa"` spelled out
    // and left out are one identity.
    let given = CellDielectricSpec {
        method: None,
        ..cell.dielectric.unwrap_or_default()
    };
    if let Some(mesh) = given.mesh {
        super::resolve::mesh_points(mesh, "cell.dielectric.mesh")?;
    }
    if given
        .bands
        .is_some_and(|n| n == 0 || n as usize > qemicore_pw::davidson::MAX_BANDS)
    {
        return Err(invalid(
            "cell.dielectric.bands",
            &format!(
                "between 1 and {} bands, the eigensolver's ceiling",
                qemicore_pw::davidson::MAX_BANDS
            ),
        ));
    }
    if given.cutoff_ha.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
        return Err(invalid(
            "cell.dielectric.cutoff_ha",
            "the dielectric cutoff must be positive and finite, in Hartree",
        ));
    }
    let empty = given.mesh.is_none() && given.bands.is_none() && given.cutoff_ha.is_none();
    resolved
        .spec
        .cell
        .as_mut()
        .expect("a resolved plane-wave job has a cell")
        .dielectric = (!empty).then_some(given);
    Ok(())
}

/// Refuse a band count that leaves no empty band or leaves the eigensolver no
/// room for the one band above the sum, once the electron count is known.
///
/// # Errors
/// `INVALID_INPUT` for too few bands, `UNSUPPORTED` above the ceiling.
pub(super) fn check_bands(sampling: &Sampling, electrons: f64) -> Result<()> {
    let occupied = filled(electrons);
    if sampling.bands >= qemicore_pw::davidson::MAX_BANDS {
        return Err(unsupported(
            &format!(
                "{} bands in the dielectric sum of the plane-wave engine",
                sampling.bands
            ),
            &format!(
                "the block eigensolver stops at {} bands, and one more than the sum is solved to find where a degenerate multiplet ends; set cell.dielectric.bands",
                qemicore_pw::davidson::MAX_BANDS
            ),
        ));
    }
    if sampling.bands <= occupied {
        return Err(invalid(
            "cell.dielectric.bands",
            &format!(
                "{} bands hold no empty band above the {occupied} filled ones: the polarisation sums transitions from occupied to empty bands",
                sampling.bands
            ),
        ));
    }
    Ok(())
}

/// Refuse a sum whose last band is degenerate with the band above it at
/// some mesh point: half a multiplet in the sum breaks the crystal's
/// symmetry, and the tensor it gives is wrong in a way no warning repairs
/// (silicon at Γ with six bands keeps two of the three Γ15 states and its
/// tensor is anisotropic by a third).
///
/// # Errors
/// `UNSUPPORTED` naming the mesh point, the two energies and the counts that
/// keep the multiplet whole.
pub(super) fn check_multiplets(states: &bloch::Bloch, bands: usize) -> Result<()> {
    for k in 0..states.kpoints() {
        let energies = states.eigenvalues(k);
        let (Some(&last), Some(&above)) = (energies.get(bands - 1), energies.get(bands)) else {
            continue;
        };
        if above - last < DEGENERACY {
            let below = energies[..bands]
                .iter()
                .rposition(|&e| last - e >= DEGENERACY)
                .map_or(0, |index| index + 1);
            let top = energies
                .iter()
                .position(|&e| e - last >= DEGENERACY)
                .unwrap_or(energies.len());
            return Err(unsupported(
                &format!(
                    "a dielectric sum of {bands} bands that splits a degenerate multiplet at mesh point {k} (band {} at {last} Ha and band {bands} at {above} Ha, within {DEGENERACY:e} Ha)",
                    bands - 1
                ),
                &format!(
                    "half a multiplet breaks the crystal's symmetry; set cell.dielectric.bands to {below} or to at least {top}, so that the multiplet is wholly outside or inside the sum"
                ),
            ));
        }
    }
    Ok(())
}

/// Compute the macroscopic dielectric tensor of a converged ground state.
/// The Bloch states are solved for one band more than the sum, which is what
/// [`check_multiplets`] reads; the sum takes the lowest `bands`.
///
/// # Errors
/// A sum that splits a degenerate multiplet; everything `bloch::run`,
/// `head::run`, `polarisation::run` and `crpa::macroscopic_dielectric`
/// refuse, verbatim; and cancellation.
pub(super) fn build(ctx: &Ctx, ground: &Ground, resolved: &Resolved) -> Result<DielectricResult> {
    let sampling = sampling(resolved, ground.electrons);
    let states = bloch::run(
        ctx,
        ground,
        &bloch::Controls {
            mesh: sampling.mesh,
            bands: sampling.bands + 1,
            davidson: None,
        },
    )?;
    check_multiplets(&states, sampling.bands)?;
    let controls = polarisation::Controls {
        bands: sampling.bands,
        cutoff: sampling.cutoff,
        target: Vec::new(),
        elements: Elements::Automatic,
    };
    let limit = head::run(ctx, &states, &controls, Velocities::Pseudopotential)?;
    let body = polarisation::run(ctx, &states, &controls)?;
    let point = body.points.first().ok_or_else(|| QError::Internal {
        location: "plane_wave::dielectric::build".into(),
        message: "the polarisation holds no mesh point".into(),
    })?;
    let macroscopic = crpa::macroscopic_dielectric(ctx, point, &limit)?;
    Ok(DielectricResult {
        theory: THEORY.into(),
        velocities: super::downfold::velocity_name(limit.velocities).into(),
        mesh: states.mesh(),
        bands: limit.bands,
        cutoff_ha: limit.cutoff,
        plane_waves: limit.vectors.len(),
        transitions: limit.kept,
        smallest_gap_ha: body.smallest_gap,
        bloch_residual_ha: states.largest_residual(),
        tensor: macroscopic.tensor,
        tensor_without_local_fields: macroscopic.without_local_fields,
        principal: macroscopic.principal,
        principal_without_local_fields: macroscopic.principal_without_local_fields,
        average_inverse: macroscopic.average_inverse,
        convergence: CONVERGENCE.into(),
    })
}
