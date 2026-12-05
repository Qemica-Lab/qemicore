//! Restricted open-shell Kohn–Sham: `method.method = "ROHF"` with a
//! functional.
//!
//! The restricted open-shell driver takes the exchange–correlation term into
//! its two spin operators ([`qemicore_scf::rohf::run_with_contribution`]) and
//! combines them into the one effective operator its orbitals diagonalise, so
//! the energy is the unrestricted Kohn–Sham functional of a determinant whose
//! two spins share their orbitals.
//!
//! It runs as an **energy, its gradient and an optimisation on it, at one
//! basis**. The gradient is the restricted open-shell assembly on the
//! Kohn–Sham spin operators
//! ([`qemicore_scf::grad::analytic::restricted_open::gradient_with_term`])
//! with the functional's own quadrature gradient added, or central
//! differences of the energy when `task.step` asks for them. Everything else
//! that reads a restricted open-shell reference — the response behind
//! frequencies and polarizabilities, the rungs of a basis-set ladder, the
//! second-order step, the stability analysis — is written for Hartree–Fock
//! and would compute, or step on, another energy. Those are refused here, at
//! the door the planner shares, by what was asked for.

use qemicore_common::schema::job::JobSpec;
use qemicore_common::{QError, Result};

/// Whether the job names a restricted open-shell reference with a functional.
///
/// # Errors
/// The functional's own resolution failures.
pub(crate) fn requested(spec: &JobSpec) -> Result<bool> {
    if !spec.method.method.trim().eq_ignore_ascii_case("ROHF") {
        return Ok(false);
    }
    Ok(crate::execute::select_functional(spec, &mut Vec::new())?.is_some())
}

/// The properties a restricted open-shell Kohn–Sham job computes.
pub(crate) const PROPERTIES: [&str; 3] = ["energy", "gradient", "optimize"];

/// The door: an energy, its gradient or an optimisation, at one basis,
/// converged by DIIS.
///
/// # Errors
/// [`QError::Unsupported`] naming what was asked for beside the functional.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if !requested(spec)? {
        return Ok(());
    }
    let refuse = |what: String| QError::Unsupported {
        what: format!("restricted open-shell Kohn-Sham (ROHF with a functional) {what}"),
        hint: Some(
            "ROKS runs the energy, its gradient and an optimisation on it, at one basis, \
             converged by DIIS: the response, the second-order step and the stability analysis \
             of a restricted open-shell reference are Hartree-Fock ones and are not used with a \
             functional. Ask for the energy, the gradient or an optimisation, or run the open \
             shell as UHF (UKS)"
                .into(),
        ),
    };
    if !PROPERTIES.contains(&spec.task.prop.as_str()) {
        return Err(refuse(format!("with task.prop = {:?}", spec.task.prop)));
    }
    if qemicore_basis::auto::ladder::parse(&spec.method.basis)?.is_some()
        || spec.task.target.is_some()
        || spec.task.budget.is_some()
    {
        return Err(refuse(
            "with a basis-set ladder or an accuracy target".into(),
        ));
    }
    let always = spec
        .engine
        .second_order
        .as_ref()
        .and_then(|block| block.mode.as_deref())
        .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("always"));
    if always {
        return Err(refuse("with engine.second_order.mode = always".into()));
    }
    Ok(())
}
