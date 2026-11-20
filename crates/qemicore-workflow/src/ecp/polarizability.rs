//! Static dipole polarizability of an ECP Hartree–Fock reference (both
//! models), and of a def2 Kohn–Sham one ([`ks`]).
//!
//! # What is perturbed
//!
//! A uniform field `F` adds `Σ_k F_k r_k` to the one-electron Hamiltonian of
//! the *explicit valence electrons*, and that is the whole perturbation. The
//! electrons each potential replaces are not frozen orbitals kept out of
//! sight: they are absent from the model, so they cannot polarize. The
//! potentials do not depend on the field, so there is no property-operator
//! correction, and no core-polarization potential is added to stand in for the
//! missing response. The effective ions are fixed point charges whose field
//! energy is linear in `F` and drops out of a second derivative.
//!
//! What is published is therefore `α_ij = −∂²E/∂F_i∂F_j` of the valence model
//! energy: a valence-model polarizability. It is not an all-electron
//! polarizability and not an experimental one. For a molecule of hydrogen and
//! helium alone through the composite pair no core is replaced, and the number
//! is then the ordinary Hartree–Fock polarizability of the pair's basis.
//!
//! # How
//!
//! The model attraction — local and semilocal projector terms together — is a
//! fixed one-electron matrix, so the orbital Hessian is the ordinary
//! Hartree–Fock one with that matrix inside the Fock operator. The response is
//! solved by the coupled-perturbed solver every other route uses
//! ([`qemicore_scf::cphf::operators`]); nothing here is a second solver. This
//! module rebuilds the operators of the job's one converged reference — the
//! kinetic matrix, the retained model attraction and the dense native
//! integrals at the screening the SCF used — forms the physical spin Fock
//! matrices, checks that they reproduce the reported energy, and hands them
//! over. No radial quadrature is repeated and no second SCF is run.
//!
//! # What is refused
//!
//! `ECP-RKS`/`ECP-UKS` on the LANL2DZ pairs: the response would need the
//! valence exchange-correlation kernel, which this route has not wired, and
//! the Hartree–Fock one is not substituted. The def2 pairs solve it with the
//! kernel of the job's own functional and grid ([`ks`]).
//! The finite-field route, which is the schema default for
//! `task.prop = "polarizability"`: the paired SCF takes no external field, so
//! the request must say `engine.response = "analytic"`. `engine.field`, a
//! reference looser than [`MAX_CONVERGENCE`], hyperpolarizability, and
//! stability analysis or file exports on the same job. The solver itself
//! refuses a reference that is not stationary and a search direction of
//! non-positive curvature; neither is worked around.
//!
//! # What is published with a warning
//!
//! A principal value of the tensor that is zero to the accuracy of the solve.
//! The field along that direction has no occupied–virtual matrix element in
//! the pair's basis — helium through the composite pair has s functions only
//! — so the zero is what this basis gives and equals the ordinary route's, but
//! nothing responded. It is published under [`EMPTY_RESPONSE`], counted in the
//! tensor's own frame, and not passed off as a polarizability.
use super::{exports::Reference, invalid};
use crate::cubes::{OrbitalSource, reference::Densities};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{ecp::EcpPolarizability, job::JobSpec, result::CalcResult},
};
use qemicore_ints::{
    Derivative, IntegralEngine, MdEngine, OneElectronOperator, Repulsion, Screening,
    relativistic::ecp::LocalTerms,
};
use qemicore_props::ecp;
use qemicore_scf::cphf::{self, operators};
use qemicore_tensor::{dense::Matrix, linalg, mean_field::TwoElectron, workspace::Reservation};

mod ks;
pub(crate) use ks::ALGORITHM as KS_ALGORITHM;

/// Request identity of a paired valence polarizability job.
pub(crate) const CONVENTION: &str = "native-paired-valence-hf-polarizability/1";
/// The response solver, as the result names it.
pub(crate) const ALGORITHM: &str = "paired-ecp-valence-static-cphf-cg/1";
/// The families whose response kernel is implemented.
pub(crate) const FAMILIES: [&str; 3] = ["ECP-RHF", "ECP-UHF", "ECP-ROHF"];
/// Loosest SCF stationarity threshold a polarizability job accepts: the
/// response is solved to [`cphf::TOLERANCE`], and a reference further from
/// stationary than that carries a first-order error the solve cannot see.
pub(crate) const MAX_CONVERGENCE: f64 = 1e-9;
/// Largest accepted difference, in Ha, between the reference energy rebuilt
/// from the response operators and the one the SCF reported.
pub(crate) const ENERGY_CONSISTENCY: f64 = 1e-8;
/// Appended to the plan rationale of a job that asks for the tensor.
pub(super) const RATIONALE: &str = "; static coupled-perturbed HF polarizability of the explicit valence electrons on that one reference: replaced cores do not respond, no core-polarization or property-operator correction";
pub(crate) const OMISSION: &str = "ECP static polarizability is the coupled-perturbed Hartree-Fock response of the explicit valence electrons to a uniform field. The electrons each potential replaces are absent from the model and do not respond: no core polarization, core-polarization potential, effective property-operator correction or reconstructed core density is included, and neither are correlation, nuclear relaxation, vibrational or frequency-dependent contributions. Neither embedded pair has diffuse or polarization functions: Na and Cl carry s and p shells only, H and He s shells only. This is a valence-model quantity, not an all-electron or experimental polarizability; the energy budget does not bound this tensor and its physical accuracy is not certified.";
/// Warning code of a tensor with a principal value the solve cannot tell from
/// zero: a direction in which the basis gives the valence electrons no way to
/// respond.
pub(crate) const EMPTY_RESPONSE: &str = "RESPONSE_SPACE_EMPTY";
const STAGE: &str = "ecp/polarizability";

/// An ECP-HF or ECP-KS polarizability job; a correlated or multireference
/// one is finite-field ([`super::numerical`]).
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop.eq_ignore_ascii_case("polarizability")
        && !super::numerical::field_requested(spec)
}

pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop = polarizability; engine.response = analytic",
        "methods": FAMILIES, "result": "ecp.polarizability",
        "convention": ecp::POLARIZABILITY_CONVENTION, "request_convention": CONVENTION,
        "algorithm": ALGORITHM,
        "model": "static response of the explicit valence electrons of the paired model to a uniform field; a valence-model polarizability, not an all-electron or experimental one",
        "perturbation": "valence position matrices about the physical nuclear charge centre; the potentials are field independent and the effective ions are fixed point charges",
        "origin": "physical nuclear charge centre; the tensor does not depend on it",
        "reference": "the job's one converged valence HF reference, with the retained model attraction inside the Fock operator",
        "no_replaced_core": "a molecule of H and He alone through LANL2DZ+6-31G replaces no core; its tensor is the ordinary Hartree-Fock polarizability of the pair's basis",
        "response_tolerance": cphf::TOLERANCE, "max_scf_convergence": MAX_CONVERGENCE,
        "energy_consistency": ENERGY_CONSISTENCY,
        "residual": "CG recurrence, not an independently recomputed true residual",
        "core_response": false, "core_polarization_potential": false,
        "property_operator_correction": false, "additional_scf": false,
        "finite_field": false, "finite_frequency": false, "kohn_sham": false,
        "hyperpolarizability": false, "nuclear_relaxation": false,
        "stability_analysis": false, "exports": false,
        "warnings": [super::WARNING, "BASIS_NOT_DIFFUSE"],
        "conditional_warnings": [{
            "code": EMPTY_RESPONSE,
            "when": "one or more principal values of the tensor are zero to the response tolerance, relative to the largest: the field along them has no occupied-virtual matrix element in the basis, so that zero is a basis artefact and not a polarizability"
        }],
        "cache_native_replay_required": true, "physical_accuracy_certified": false,
        "external_resources_required": false,
        "uncertainty_omission": OMISSION,
        "unsupported": [
            "ECP-RKS and ECP-UKS polarizability on the LANL2DZ pairs (the def2 pairs have it: ecp.def2.polarizability)",
            "finite-field polarizability and engine.field",
            "frequency-dependent polarizability",
            "hyperpolarizability",
            "core polarization and core-polarization potentials",
            "engine.stability and cube or Molden exports on a polarizability job"
        ]
    })
}

/// Refuse, by name, every polarizability request this route cannot answer.
/// A job that asks for another property is not judged here.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if spec.task.prop.eq_ignore_ascii_case("hyperpolarizability") {
        return Err(invalid(
            "task.prop",
            "first hyperpolarizability is not implemented on paired ECP jobs: the paired SCF takes no external field to difference and there is no quadratic response solver",
        ));
    }
    if !requested(spec) {
        return Ok(());
    }
    // The def2 pairs solve the Kohn-Sham response with the valence
    // exchange-correlation kernel ([`ks`]); the paired LANL2DZ route has no
    // such kernel wired and refuses rather than substitute the HF one.
    if super::ks::requested(spec) && !super::general::route(spec) {
        return Err(invalid(
            "task.prop",
            "static polarizability of paired LANL2DZ ECP-RKS/ECP-UKS is not implemented: it needs the valence exchange-correlation response kernel, and the Hartree-Fock kernel is not substituted; use ECP-RHF, ECP-UHF or ECP-ROHF, or a def2 pair, whose Kohn-Sham polarizability is implemented",
        ));
    }
    if spec.engine.field.is_some() {
        return Err(invalid(
            "engine.field",
            "the analytic response takes no field step; engine.field belongs to the finite-field route, which paired ECP jobs do not implement",
        ));
    }
    match spec.engine.response.as_deref() {
        Some(route) if route.eq_ignore_ascii_case("analytic") => {}
        Some(route) if route.eq_ignore_ascii_case("finite-field") => {
            return Err(invalid(
                "engine.response",
                "finite-field polarizability is not implemented on paired ECP jobs: the paired SCF takes no external field; request analytic",
            ));
        }
        Some(_) => return Err(invalid("engine.response", "requires analytic")),
        None => {
            return Err(invalid(
                "engine.response",
                "paired ECP polarizability is the analytic coupled-perturbed Hartree-Fock response only; the schema default, finite-field, is not implemented on this route, so set engine.response = \"analytic\"",
            ));
        }
    }
    if spec
        .engine
        .convergence
        .is_some_and(|c| c.is_nan() || c > MAX_CONVERGENCE)
    {
        return Err(invalid(
            "engine.convergence",
            "a polarizability job requires SCF stationarity of 1e-9 or tighter (default 1e-11): the response is solved to 1e-9 on a reference assumed stationary",
        ));
    }
    Ok(())
}

// What this module itself owns while the response is solved, held as one
// reservation for the whole solve: the retained kinetic/core matrix, three
// position and two Fock matrices, the provider's four Coulomb/exchange
// outputs they are formed from and the energy contraction's temporaries.
// Sixty-four matrices is a round bound on those, in one MiB class. None of it
// is free budget: the admission-only checks the provider (four outputs) and
// the shared Hessian constructor (sixteen matrices) make while the solver's
// reservation is held are met by the sixteen matrices
// `operators::workspace_bytes` quotes beyond that reservation and by the
// position and kinetic quotes, which have been released by then.
fn matrices_bytes(functions: usize) -> Result<u64> {
    functions
        .checked_mul(functions)
        .and_then(|n| n.checked_mul(64 * size_of::<f64>()))
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .map(|n| n.max(1 << 20))
        .ok_or_else(overflow)
}

fn overflow() -> QError {
    invalid("polarizability", "response workspace overflow")
}

/// Complete additional allowance of the response stage: matrices, the three
/// position operators, one kinetic matrix, the dense native integrals and the
/// shared solver's own quote. Zero for a job that did not ask.
pub(super) fn workspace_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    if !requested(spec) {
        return Ok(0);
    }
    let basis = pair.basis();
    // Paired workflow already enforces <=32 AOs before this quote.
    let functions = basis.n_functions();
    [
        matrices_bytes(functions)?,
        ecp::field_operators_bytes(ctx, pair)?,
        MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?,
        MdEngine::eri_dense_workspace_bytes(ctx, basis)?,
        operators::workspace_bytes(functions, 3)?,
        if super::ks::requested(spec) {
            ks::extra_bytes(ctx, spec, pair)?
        } else {
            0
        },
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .filter(|&n| isize::try_from(n).is_ok())
    .ok_or_else(overflow)
}

/// Solve and publish the valence response of the reference just recorded.
///
/// `model` is the Hamiltonian the reference retained and `reference` its
/// orbitals and densities; the latter is only built when the tensor was asked
/// for. Nothing is written unless the whole solve succeeds.
pub(super) fn record<'a>(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    result: &mut CalcResult,
    model: &LocalTerms,
    reference: impl FnOnce() -> Reference<'a>,
) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(workspace_bytes(ctx, spec, pair)?)?;
    let stage = work.stage(STAGE);
    let solved = solve(
        stage.ctx(),
        spec,
        pair,
        model,
        &reference(),
        result.energy.total,
    )?;
    publish(stage.ctx(), spec, result, solved)?;
    drop(stage);
    work.check_cancelled()
}

/// Solve and publish the Kohn–Sham response of a def2 reference just
/// recorded ([`ks`]). Nothing is written unless the whole solve succeeds.
pub(super) fn record_ks(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    result: &mut CalcResult,
    state: &qemicore_scf::model::ks::KohnSham<'_>,
) -> Result<()> {
    if !requested(spec) {
        return Ok(());
    }
    ctx.check_cancelled()?;
    let work = ctx.reserve_memory(workspace_bytes(ctx, spec, pair)?)?;
    let stage = work.stage(STAGE);
    let solved = ks::solve(stage.ctx(), spec, pair, state, result.energy.total)?;
    publish(stage.ctx(), spec, result, solved)?;
    drop(stage);
    work.check_cancelled()
}

/// Write a solved tensor into the result with the omission and warnings it
/// carries, after counting its vanishing principal values.
fn publish(
    ctx: &Ctx,
    spec: &JobSpec,
    result: &mut CalcResult,
    solved: EcpPolarizability,
) -> Result<()> {
    let empty = vanishing_principal_values(ctx, &solved.au)?;
    ctx.check_cancelled()?;
    result
        .ecp
        .as_mut()
        .expect("recorded ECP reference")
        .polarizability = Some(solved);
    let general = super::general::route(spec);
    result.unc.omitted.push(
        if super::ks::requested(spec) {
            super::general::KS_POLARIZABILITY_OMISSION
        } else if general {
            super::general::POLARIZABILITY_OMISSION
        } else {
            OMISSION
        }
        .into(),
    );
    result.warnings.push(Warning {
        code: "BASIS_NOT_DIFFUSE".into(),
        severity: Severity::Warning,
        stage: STAGE.into(),
        message: format!(
            "a polarizability in {:?} has no diffuse functions to describe the valence density's outer tail, where the response lives, and may underestimate the response; {}",
            spec.method.basis,
            if general {
                "def2-SVP and def2-TZVP are not augmented (the diffuse def2 sets, def2-SVPD and def2-TZVPD, are not embedded)"
            } else {
                "neither embedded paired basis is augmented"
            }
        ),
    });
    if empty > 0 {
        result.warnings.push(Warning {
            code: EMPTY_RESPONSE.into(),
            severity: Severity::Warning,
            stage: STAGE.into(),
            message: format!(
                "{empty} of the three principal values of this tensor are zero to the response tolerance ({:e} of the largest). On a stable reference that happens only where the field has no occupied-virtual matrix element in {:?}: the valence electrons have nothing to respond with along such a direction, and the zero is an artefact of the basis, not a polarizability of the molecule in that direction",
                cphf::TOLERANCE,
                spec.method.basis
            ),
        });
    }
    Ok(())
}

/// How many principal values of the symmetrized tensor are zero to the
/// accuracy the response was solved to: `|α_p| ≤ TOLERANCE · max_q |α_q|`,
/// which counts all three when the tensor is zero.
///
/// Where the orbital Hessian is positive definite, `α_uu = g_u·H⁻¹·g_u`
/// vanishes only where `g_u` does: the field along `u` has no occupied–virtual
/// matrix element in this basis. The solver certifies positive curvature along
/// the directions it searched and not over the whole rotation space, which is
/// why the warning says "on a stable reference". The count is taken in the
/// tensor's own frame, so it does not depend on how the molecule is turned;
/// the solver's `iterations[k] == 0` would catch only a Cartesian axis.
///
/// The tensor is divided by its largest entry first: the eigensolver stops at
/// an absolute off-diagonal size, which would leave a tensor that is small
/// throughout undiagonalized.
fn vanishing_principal_values(ctx: &Ctx, au: &[[f64; 3]; 3]) -> Result<usize> {
    if au.iter().flatten().all(|&value| value == 0.) {
        return Ok(3);
    }
    let scale = au.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut tensor = Matrix::zeros(3, 3);
    for (i, row) in au.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            tensor.set(i, j, value / scale);
        }
    }
    let (values, _) = linalg::eigh(ctx, &tensor)?;
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    Ok(values
        .iter()
        .filter(|v| v.abs() <= cphf::TOLERANCE * largest)
        .count())
}

fn solve(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    model: &LocalTerms,
    reference: &Reference<'_>,
    reported_energy: f64,
) -> Result<EcpPolarizability> {
    let (mol, basis) = (pair.molecule(), pair.basis());
    let functions = basis.n_functions();
    if model.attraction.rows() != functions || model.attraction.cols() != functions {
        return Err(mismatch(
            "the retained model attraction is not in the pair's valence basis",
        ));
    }
    let _matrices = Reservation::new(ctx, matrices_bytes(functions)?)?;
    let field = ecp::field_operators(ctx, pair)?;
    let core = core_matrix(ctx, mol, basis, model)?;
    let quoted = MdEngine::eri_dense_workspace_bytes(ctx, basis)?;
    let _integrals = Reservation::new(ctx, quoted)?;
    let eri = integrals(ctx, basis, quoted)?;
    ctx.check_cancelled()?;
    let (label, energy, raw) = respond(
        ctx,
        &spec.method.method,
        reference,
        &core,
        &eri,
        &field.position,
    )?;
    ctx.check_cancelled()?;
    // The operators probed must be the ones that were converged: the
    // stationarity test inside the solver sees the orbital gradient, this
    // sees the energy, ion repulsion included.
    let reference_energy_change = (energy + model.nuclear_repulsion - reported_energy).abs();
    if !reference_energy_change.is_finite() || reference_energy_change > ENERGY_CONSISTENCY {
        return Err(mismatch(
            "the Fock operator rebuilt for the response does not reproduce the converged reference energy",
        ));
    }
    block(
        pair,
        &field.origin,
        label,
        &raw,
        reference_energy_change,
        ALGORITHM,
    )
}

/// The kinetic matrix plus the retained model attraction: the one-electron
/// operator the reference was converged with.
fn core_matrix(
    ctx: &Ctx,
    mol: &qemicore_mol::Molecule,
    basis: &qemicore_basis::BasisSet,
    model: &LocalTerms,
) -> Result<Matrix<f64>> {
    let quoted = MdEngine::core_one_electron_workspace_bytes(ctx, basis, 0)?;
    let _kinetic = Reservation::new(ctx, quoted)?;
    let scratch = ctx.child("kinetic").with_memory_limit(quoted);
    MdEngine
        .one_electron(
            &scratch,
            mol,
            basis,
            OneElectronOperator::Kinetic,
            Derivative::Value,
        )?
        .axpy(1., &model.attraction)
}

/// The integrals of the reference itself: dense, at the SCF's screening.
/// `quoted` is the caller's admission for them, held while they live.
fn integrals(ctx: &Ctx, basis: &qemicore_basis::BasisSet, quoted: u64) -> Result<Repulsion> {
    let scratch = ctx.child("integrals").with_memory_limit(quoted);
    Ok(Repulsion::Dense(MdEngine.eri_dense(
        &scratch,
        basis,
        Screening::default(),
        Derivative::Value,
    )?))
}

/// Form the physical Fock matrices of the reference from its own operators
/// and solve the three field directions with the shared response solver.
/// Returns the reference label, the valence electronic energy those Fock
/// matrices imply, and the raw response.
fn respond(
    ctx: &Ctx,
    method: &str,
    reference: &Reference<'_>,
    core: &Matrix<f64>,
    provider: &dyn TwoElectron<Value = f64>,
    position: &[Matrix<f64>],
) -> Result<(&'static str, f64, cphf::Response)> {
    Ok(match (method, reference.orbitals, reference.densities) {
        ("ECP-RHF", OrbitalSource::Restricted(set), Densities::Closed(density)) => {
            let fock = core.axpy(1., &provider.build_g(ctx, density)?)?;
            let energy = 0.5 * contract(density, &core.axpy(1., &fock)?);
            let raw = operators::solve_rhf(
                ctx,
                &fock,
                set.coefficients,
                set.occupied,
                provider,
                position,
            )?;
            ("RHF", energy, raw)
        }
        (
            "ECP-UHF",
            OrbitalSource::Unrestricted { alpha, beta },
            Densities::Spins(density_alpha, density_beta),
        ) => {
            let densities = [density_alpha, density_beta];
            let fock = physical_focks(ctx, core, provider, densities)?;
            let energy = spin_energy(core, &fock, densities)?;
            let raw = operators::solve_uhf(
                ctx,
                [&fock[0], &fock[1]],
                [alpha.coefficients, beta.coefficients],
                [alpha.occupied, beta.occupied],
                provider,
                position,
            )?;
            ("UHF", energy, raw)
        }
        (
            "ECP-ROHF",
            OrbitalSource::RestrictedOpen {
                coefficients,
                alpha,
                beta,
                ..
            },
            Densities::Spins(density_alpha, density_beta),
        ) => {
            let densities = [density_alpha, density_beta];
            let fock = physical_focks(ctx, core, provider, densities)?;
            let energy = spin_energy(core, &fock, densities)?;
            let raw = operators::solve_rohf(
                ctx,
                [&fock[0], &fock[1]],
                coefficients,
                [alpha, beta],
                provider,
                position,
            )?;
            ("ROHF", energy, raw)
        }
        _ => {
            return Err(QError::Internal {
                location: "ecp::polarizability".into(),
                message: "the recorded reference is not the requested Hartree-Fock family".into(),
            });
        }
    })
}

fn block(
    pair: &PairedBasis,
    origin: &[f64; 3],
    label: &str,
    raw: &cphf::Response,
    reference_energy_change: f64,
    algorithm: &str,
) -> Result<EcpPolarizability> {
    if raw.tensor.len() != 3 || raw.tensor.iter().any(|row| row.len() != 3) {
        return Err(QError::Internal {
            location: "ecp::polarizability".into(),
            message: "the response solver did not return three field directions".into(),
        });
    }
    let raw_au = std::array::from_fn(|k| std::array::from_fn(|l| raw.tensor[k][l]));
    let summary = ecp::valence_polarizability(&raw_au)?;
    if raw.iterations.len() != 3 || !raw.residual.is_finite() || raw.residual > cphf::TOLERANCE {
        return Err(QError::Numeric {
            operation: "ecp.polarizability".into(),
            message: "the response solve returned without its three converged directions".into(),
        });
    }
    Ok(EcpPolarizability {
        convention: ecp::POLARIZABILITY_CONVENTION.into(),
        algorithm: algorithm.into(),
        reference: label.into(),
        au: summary.tensor_au,
        raw_au,
        isotropic_au: summary.isotropic(),
        anisotropy_au: summary.anisotropy(),
        asymmetry: summary.asymmetry,
        iterations: raw.iterations.clone(),
        relative_residual: raw.residual,
        tolerance: cphf::TOLERANCE,
        reference_energy_change,
        origin_bohr: *origin,
        replaced_core_electrons: pair.removed_core_electrons(),
        core_response: false,
    })
}

/// The physical, unshifted alpha and beta Fock matrices of the reference.
fn physical_focks(
    ctx: &Ctx,
    core: &Matrix<f64>,
    provider: &dyn TwoElectron<Value = f64>,
    densities: [&Matrix<f64>; 2],
) -> Result<[Matrix<f64>; 2]> {
    let (ja, ka, jb, kb) = provider.build_jk_pair(ctx, densities[0], densities[1])?;
    let common = core.axpy(1., &ja.axpy(1., &jb)?)?;
    Ok([common.axpy(-1., &ka)?, common.axpy(-1., &kb)?])
}

/// `½ Σ_σ Tr[P_σ (h + F_σ)]`, the valence electronic energy.
fn spin_energy(
    core: &Matrix<f64>,
    fock: &[Matrix<f64>; 2],
    densities: [&Matrix<f64>; 2],
) -> Result<f64> {
    Ok(0.5
        * (contract(densities[0], &core.axpy(1., &fock[0])?)
            + contract(densities[1], &core.axpy(1., &fock[1])?)))
}

/// `Σ_μν a_μν b_μν` in storage order.
fn contract(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| x * y)
        .sum()
}

fn mismatch(message: &str) -> QError {
    invalid("polarizability.reference", message)
}

/// The refusals no public request can reach: the job always hands this module
/// the reference it has just converged. What the tensor is compared against
/// lives in `tests/tests/ecp_polarizability_jobs.rs`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecp::{canonical, config, sites};
    use qemicore_basis::ecp_library;
    use qemicore_mol::io;
    use qemicore_scf::model::extended;

    const COMPOSITE: &str = "LANL2DZ+6-31G";
    const NAH: &str = "Na 0 0 0\nH 0.3 -0.2 1.9";

    fn job(method: &str, prop: &str) -> JobSpec {
        let mut document = serde_json::json!({
            "mol": {"geom": NAH},
            "method": {"method": method, "basis": COMPOSITE},
            "task": {"prop": prop}
        });
        if prop == "polarizability" {
            document["engine"] = serde_json::json!({"response": "analytic"});
        }
        canonical(&serde_json::from_value(document).unwrap()).unwrap()
    }

    fn pair(ctx: &Ctx, basis: &str, geom: &str, mult: u32) -> PairedBasis {
        let mol = io::parse(geom, io::Format::Xyz, 0, mult).unwrap();
        ecp_library::build(ctx, basis, &mol).unwrap()
    }

    fn refusal(result: Result<EcpPolarizability>) -> String {
        match result.unwrap_err() {
            QError::InvalidInput { field, message } => {
                assert_eq!(field, "ecp.polarizability.reference");
                message
            }
            other => panic!("expected a reference refusal, got {other:?}"),
        }
    }

    #[test]
    fn operators_that_are_not_those_of_the_reference_are_refused() {
        let ctx = Ctx::new();
        let spec = job("ECP-RHF", "polarizability");
        let pair = pair(&ctx, COMPOSITE, NAH, 1);
        let state = extended::run_rhf(
            &ctx,
            pair.molecule(),
            pair.basis(),
            &sites(&pair),
            config::settings(&spec),
        )
        .unwrap()
        .result;
        let reference = Reference::closed(
            &state.scf.coefficients,
            &state.scf.orbital_energies,
            state.scf.n_occupied,
            &state.scf.density,
        );
        let model = &state.model.hamiltonian;
        let energy = state.scf.energy_total;

        let accepted = solve(&ctx, &spec, &pair, model, &reference, energy).unwrap();
        assert!(accepted.reference_energy_change <= ENERGY_CONSISTENCY);
        assert_eq!(accepted.reference, "RHF");
        assert_eq!(accepted.replaced_core_electrons, 10);
        assert!(!accepted.core_response);

        // A reported energy the rebuilt operators do not give, either way.
        for shift in [1e-6, -1e-6] {
            let message = refusal(solve(&ctx, &spec, &pair, model, &reference, energy + shift));
            assert!(message.contains("does not reproduce"), "{message}");
        }
        // The same disagreement placed in the model's ion repulsion.
        let mut other = model.clone();
        other.nuclear_repulsion += 1e-6;
        let message = refusal(solve(&ctx, &spec, &pair, &other, &reference, energy));
        assert!(message.contains("does not reproduce"), "{message}");
        // A model attraction the orbitals were not converged in: the shared
        // solver sees an orbital gradient and refuses before any tensor.
        let mut other = model.clone();
        other.attraction = model.attraction.axpy(1e-3, &model.attraction).unwrap();
        let error = solve(&ctx, &spec, &pair, &other, &reference, energy).unwrap_err();
        assert!(error.to_string().contains("not stationary"), "{error}");
        // An attraction that is not in this basis at all.
        let mut other = model.clone();
        other.attraction = Matrix::zeros(1, 1);
        let message = refusal(solve(&ctx, &spec, &pair, &other, &reference, energy));
        assert!(
            message.contains("not in the pair's valence basis"),
            "{message}"
        );
        // A reference of another family than the one the job names.
        let unrestricted = job("ECP-UHF", "polarizability");
        let error = solve(&ctx, &unrestricted, &pair, model, &reference, energy).unwrap_err();
        assert!(matches!(error, QError::Internal { .. }), "{error:?}");
        assert_eq!(error.code(), "INTERNAL");

        drop(state);
        drop(pair);
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn an_incomplete_or_unconverged_response_publishes_no_block() {
        let ctx = Ctx::new();
        let pair = pair(&ctx, "LANL2DZ", "Na 0 0 0", 2);
        let origin = [0.1_f64, 0.2, 0.3];
        let good = cphf::Response {
            tensor: vec![vec![2., 0.25, 0.], vec![0.75, 3., 0.], vec![0., 0., 4.]],
            iterations: vec![5, 6, 7],
            residual: 1e-10,
        };
        let block =
            |raw: &cphf::Response| super::block(&pair, &origin, "UHF", raw, 2e-9, ALGORITHM);
        let published = block(&good).unwrap();
        // Halves and quarters in, so the published numbers are exact.
        for (got, expected) in [
            (published.raw_au[0][1], 0.25_f64),
            (published.raw_au[1][0], 0.75),
            (published.au[0][1], 0.5),
            (published.au[1][0], 0.5),
            (published.asymmetry, 0.5),
            (published.isotropic_au, 3.),
            (published.relative_residual, 1e-10),
            (published.tolerance, 1e-9),
            (published.reference_energy_change, 2e-9),
        ] {
            assert_eq!(got.to_bits(), expected.to_bits(), "{got} vs {expected}");
        }
        assert_eq!(published.iterations, [5, 6, 7]);
        assert_eq!(
            published.origin_bohr.map(f64::to_bits),
            origin.map(f64::to_bits)
        );
        assert_eq!(published.replaced_core_electrons, 10);
        assert!(!published.core_response);

        let altered = |change: &dyn Fn(&mut cphf::Response)| {
            let mut raw = good.clone();
            change(&mut raw);
            block(&raw).unwrap_err()
        };
        // Not three field directions of three components.
        for error in [
            altered(&|r| {
                r.tensor.pop();
            }),
            altered(&|r| {
                r.tensor[1].pop();
            }),
        ] {
            assert!(matches!(error, QError::Internal { .. }), "{error:?}");
        }
        // Not three converged solves, or not a finite tensor.
        for error in [
            altered(&|r| {
                r.iterations.pop();
            }),
            altered(&|r| r.residual = 2. * cphf::TOLERANCE),
            altered(&|r| r.residual = f64::NAN),
            altered(&|r| r.tensor[2][0] = f64::NAN),
            altered(&|r| r.tensor[1][1] = f64::INFINITY),
        ] {
            assert!(matches!(error, QError::Numeric { .. }), "{error:?}");
        }
    }

    /// Tensors of known spectrum, turned out of the Cartesian frame by an
    /// exact rational rotation so that no row or column is zero.
    #[test]
    fn vanishing_principal_values_are_counted_in_the_tensors_own_frame() {
        let ctx = Ctx::new();
        // Columns are orthonormal: (1,2,2)/3, (2,1,-2)/3, (2,-2,1)/3.
        let q = [[1., 2., 2.], [2., 1., -2.], [2., -2., 1.]].map(|row| row.map(|v: f64| v / 3.));
        let turned = |spectrum: [f64; 3]| -> [[f64; 3]; 3] {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| q[i][k] * spectrum[k] * q[j][k]).sum())
            })
        };
        let count = |au: [[f64; 3]; 3]| vanishing_principal_values(&ctx, &au).unwrap();
        // Symmetrized as the published tensor is.
        let count_turned = |spectrum| {
            let t = turned(spectrum);
            count(std::array::from_fn(|i| {
                std::array::from_fn(|j| 0.5 * (t[i][j] + t[j][i]))
            }))
        };
        for (spectrum, expected) in [
            ([9.5, 9.5, 19.4], 0),
            ([0.344, 0.344, 3.682], 0),
            ([0., 4., 7.], 1),
            ([0., 0., 5.], 2),
            ([0., 0., 0.], 3),
            // Rounding of a direction with no response, and a small response
            // the solve does resolve.
            ([3e-12, 0., 5.], 2),
            ([-3e-12, 2., 5.], 1),
            ([5e-6, 2., 5.], 0),
            // The scale is the tensor's own, not an absolute one.
            ([0., 3e-12, 5e-12], 1),
            ([4e-12, 3e-12, 5e-12], 0),
        ] {
            assert_eq!(count_turned(spectrum), expected, "{spectrum:?}");
        }
        // The threshold is the tolerance the response is solved to.
        assert_eq!(count([[1., 0., 0.], [0., 1., 0.], [0., 0., 0.5e-9]]), 1);
        assert_eq!(count([[1., 0., 0.], [0., 1., 0.], [0., 0., 2e-9]]), 0);
        // A zero Cartesian row, the one case the solver's own count would see.
        assert_eq!(count([[0., 0., 0.], [0., 2., 0.5], [0., 0.5, 3.]]), 1);
        assert!(vanishing_principal_values(&ctx, &[[f64::NAN; 3]; 3]).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn the_quote_is_zero_unless_asked_and_covers_the_shared_solver() {
        // 64 n² doubles, rounded up to whole mebibytes and never below one.
        assert_eq!(matrices_bytes(1).unwrap(), 1 << 20);
        assert_eq!(matrices_bytes(32).unwrap(), 1 << 20);
        assert_eq!(matrices_bytes(64).unwrap(), 2 << 20);
        assert_eq!(matrices_bytes(65).unwrap(), 3 << 20);
        assert!(matrices_bytes(usize::MAX).is_err());

        let ctx = Ctx::new();
        let pair = pair(&ctx, COMPOSITE, NAH, 1);
        for prop in ["energy", "dipole", "quadrupole", "gradient"] {
            let spec = job("ECP-RHF", prop);
            assert_eq!(workspace_bytes(&ctx, &spec, &pair).unwrap(), 0, "{prop}");
        }
        // Asked for, it is more than the two largest things it has to hold:
        // the dense integrals and what the shared solver quotes for itself.
        let functions = pair.basis().n_functions();
        let asked = workspace_bytes(&ctx, &job("ECP-RHF", "polarizability"), &pair).unwrap();
        assert!(
            asked
                > MdEngine::eri_dense_workspace_bytes(&ctx, pair.basis()).unwrap()
                    + operators::workspace_bytes(functions, 3).unwrap()
        );
    }
}
