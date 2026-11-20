//! Density-functional perturbation theory at Γ ([`qemicore_pw::dfpt`]) on a
//! plane-wave ground state: the electronic dielectric tensor `ε∞` and the
//! Born effective charges, from the response to a homogeneous electric
//! field. Two requests reach it:
//!
//! - `task.prop = "dielectric"` with `cell.dielectric.method = "dfpt"`:
//!   `plane_wave.dfpt` instead of the random-phase tensor, with the charge
//!   sum rule's defect reported and nothing imposed;
//! - `task.prop = "phonons"` with `cell.phonons.born = "dfpt"`: the same
//!   response on the primitive cell's ground state, whose charges and `ε∞`
//!   the non-analytic term at the zone centre then uses instead of supplied
//!   ones (`born_charges` and `epsilon_infinity` are refused beside it).
//!
//! Only the field is solved: the force constants come from the phonon
//! job's displaced supercells, and the dielectric job needs none.
//!
//! # What is refused
//!
//! By name, before anything runs: a slab, a spin-polarised or non-collinear
//! ground state, DFT+U, a meta-GGA or hybrid functional, smeared
//! occupations (a metal) and a space-group reduced mesh — each a case the
//! response does not treat. A closed gap met during the solve is the
//! engine's refusal, verbatim, on a failed result.

use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{
        cell::{PlaneWaveSmearing, PlaneWaveSymmetry},
        materials::{DfptConvergence, DfptResult},
    },
};
use qemicore_pw::{dfpt, scf::Ground};
use qemicore_tensor::dense::Matrix;

use super::{Resolved, unsupported};

/// The written spelling of the method, in both requests.
pub(crate) const DFPT: &str = "dfpt";

/// The level of theory every result states.
pub(crate) const THEORY: &str = "Density-functional perturbation theory at q = Γ for an insulator: the Sternheimer response of the occupied states to a homogeneous electric field with the exchange–correlation kernel of the ground state's functional; ε∞ from eq. 49 and Z* from the mixed second derivative (Baroni et al. 2001)";

/// Refuse, from the document alone, a ground state the response does not
/// treat.
///
/// # Errors
/// `UNSUPPORTED` naming the request and the member.
pub(super) fn admit(resolved: &Resolved, request: &str) -> Result<()> {
    let cell = resolved.cell();
    let block = resolved.block();
    let functional = resolved.spec.method.functional.as_str();
    let what = if cell.periodic != [true; 3] {
        Some("a slab")
    } else if cell.spin.is_some() {
        Some("a non-collinear ground state")
    } else if block.spin.is_some_and(|s| s.polarised) {
        Some("a spin-polarised ground state")
    } else if block.hubbard.as_ref().is_some_and(|h| !h.is_empty()) {
        Some("a ground state with a Hubbard term")
    } else if super::resolve::is_hybrid(functional) {
        Some("a hybrid functional (the exact-exchange response kernel is not implemented)")
    } else if functional == super::resolve::SCAN {
        Some("a meta-GGA (SCAN)")
    } else if block
        .occupations
        .is_some_and(|o| o.kind != PlaneWaveSmearing::Fixed)
    {
        Some("smeared occupations (a metal's occupation response is not implemented)")
    } else if block.symmetry == Some(PlaneWaveSymmetry::SpaceGroup) {
        Some("a space-group reduced k mesh (the responses are not symmetrised)")
    } else {
        None
    };
    match what {
        Some(what) => Err(unsupported(
            &format!(
                "{request} by density-functional perturbation theory on {what} with the plane-wave engine"
            ),
            "DFPT at Γ treats a bulk insulator: an unpolarised LDA or PBE ground state with fixed occupations, without DFT+U, on the time-reversal mesh",
        )),
        None => Ok(()),
    }
}

/// Solve the electric-field response of `ground` and record it.
///
/// # Errors
/// Everything `dfpt::run` refuses, verbatim — a closed gap, an unconverged
/// ground state — and cancellation.
pub(super) fn run(
    ctx: &Ctx,
    ground: &Ground,
    resolved: &Resolved,
    requested_by: &str,
) -> Result<DfptResult> {
    let report = dfpt::run(
        ctx,
        ground,
        resolved.functional.as_ref(),
        &dfpt::Request {
            q: [0.0; 3],
            electric_field: true,
            displacements: Vec::new(),
        },
        &dfpt::Settings::default(),
    )?;
    let dielectric = report
        .dielectric
        .ok_or_else(|| qemicore_common::QError::Internal {
            location: "plane_wave::dfpt::run".into(),
            message: "the field response returned no dielectric tensor".into(),
        })?;
    let mut matrix = Matrix::zeros(3, 3);
    for (a, row) in dielectric.epsilon.iter().enumerate() {
        for (b, value) in row.iter().enumerate() {
            // The symmetric part: the tensor is symmetric to the response's
            // convergence, and its principal values are those of that part.
            matrix.set(a, b, 0.5 * (value + dielectric.epsilon[b][a]));
        }
    }
    let (values, _) = qemicore_tensor::linalg::eigh(ctx, &matrix)?;
    Ok(DfptResult {
        theory: THEORY.into(),
        requested_by: requested_by.into(),
        epsilon_infinity: dielectric.epsilon,
        principal: [values[0], values[1], values[2]],
        born_charges: dielectric.born_charges,
        neutrality_defect: dielectric.neutrality_defect,
        direct_gap_ha: report.direct_gap,
        ground_residual: report.ground_residual,
        convergence: report
            .convergence
            .iter()
            .map(|c| DfptConvergence {
                perturbation: c.perturbation.clone(),
                iterations: c.iterations,
                density_residual: c.density_residual,
                solver_residual: c.solver_residual,
                solver_iterations: c.solver_iterations,
            })
            .collect(),
        omitted: report.omitted,
    })
}
