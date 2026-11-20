//! Retained-reference static response, reusing the actual physical interaction.
//!
//! Inputs/provider/reference remain caller-owned. One parent-funded temporary
//! envelope covers physical Focks, dipoles, hashes, CPHF and provider headroom.
//! Returned small response storage is caller-owned; no SCF or provider preparation
//! is performed here. The binding module validates job/report provenance.
use super::{Input, invalid, reference};
use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_ints::{Axis, Derivative, IntegralEngine, MdEngine, OneElectronOperator};
use qemicore_props::polarizability::Polarizability;
use qemicore_scf::cphf::{self, operators};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

pub(super) const ALGORITHM: &str = "retained-native-static-cphf/1";
pub(super) const LIMITS: &str = "Static electronic HF polarizability of the full retained SCF reference at fixed geometry and basis, using the same retained two-electron interaction and native Cartesian dipoles. No additional SCF, correlated response, finite-frequency response, nuclear/basis derivative or external runtime. The CG recurrence residual is not an independently recomputed true residual or a property error bound. Positive search curvature does not certify global stability. Source/provider truncation, SCF branch continuity, basis convergence and physical response accuracy are not certified; the energy budget does not bound this tensor.";

mod binding;
pub(super) use binding::{attach, current};

pub(super) fn requested(spec: &qemicore_common::schema::job::JobSpec) -> bool {
    spec.task.prop == "polarizability"
}

pub(super) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "task.prop = polarizability; engine.response = analytic",
        "kinds": ["spectral", "thc"], "methods": ["HF", "RHF", "UHF", "ROHF"],
        "result": "polarizability", "provenance": "factorization.interaction.properties.response",
        "algorithm": ALGORITHM, "reference": "actual full retained SCF reference",
        "same_interaction": true, "additional_scf": false, "finite_frequency": false,
        "correlated_response": false, "nuclear_derivatives": false,
        "automatic_family": false, "resp_ensemble": false, "reference_exports": true,
        "cache": "bounded source/reference/report binding; optional complete native audit",
        "residual": "CG recurrence, not independently recomputed true residual",
        "physical_accuracy_certified": false, "external_resources_required": false,
        "verification_in_progress": false, "limitations": LIMITS
    })
}

#[derive(Debug)]
pub(super) struct Solved {
    pub reference: &'static str,
    pub frame_hash: String,
    pub raw: cphf::Response,
    pub polarizability: Polarizability,
}

fn matrices_bytes(n: usize) -> Result<u64> {
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(16 * 8))
        .and_then(|v| u64::try_from(v).ok())
        // Bounded canonical serialization of the actual full reference frame.
        .and_then(|v| v.checked_add(32 << 20))
        .ok_or_else(|| invalid("retained response matrix workspace overflow"))
}

pub(super) fn workspace(ctx: &Ctx, input: &Input<'_>, provider_bytes: u64) -> Result<u64> {
    let n = input.basis.n_functions();
    let response = operators::workspace_bytes(n, 3)?;
    matrices_bytes(n)?
        .checked_add(MdEngine::dipole_workspace_bytes(ctx, &input.basis)?)
        .and_then(|v| v.checked_add(response))
        .and_then(|v| v.checked_add(provider_bytes))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("retained response workspace overflow"))
}

#[allow(clippy::too_many_lines)] // Keep the three physical reference conventions explicit together.
pub(super) fn run(
    ctx: &Ctx,
    input: &Input<'_>,
    provider: &dyn TwoElectron<Value = f64>,
    provider_bytes: u64,
    reference: &reference::Reference,
) -> Result<Solved> {
    ctx.check_cancelled()?;
    if !["HF", "RHF", "UHF", "ROHF"].contains(&input.spec.method.method.as_str()) {
        return Err(invalid(
            "retained static response requires an HF reference method",
        ));
    }
    let bytes = workspace(ctx, input, provider_bytes)?;
    let _owner = Reservation::new(ctx, bytes)?;
    let work = ctx.child("response").with_memory_limit(bytes);
    let _matrices = Reservation::new(&work, matrices_bytes(input.basis.n_functions())?)?;
    let stage = work.stage("reference");
    let ctx = stage.ctx();
    ctx.check_cancelled()?;
    let n = input.basis.n_functions();
    if reference.core.rows() != n
        || reference.core.cols() != n
        || !reference.core.all_finite()
        || !reference.core.is_symmetric(1e-9)
    {
        return Err(invalid(
            "retained response requires the full finite symmetric core",
        ));
    }
    let mut dipoles = Vec::with_capacity(3);
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        let quoted = MdEngine::dipole_workspace_bytes(ctx, &input.basis)?;
        let _axis = Reservation::new(ctx, quoted)?;
        let axis_ctx = ctx.child("dipole").with_memory_limit(quoted);
        dipoles.push(MdEngine.one_electron(
            &axis_ctx,
            &input.mol,
            &input.basis,
            OneElectronOperator::Dipole(axis),
            Derivative::Value,
        )?);
        // The retained matrix is covered by _matrices after _axis is dropped.
    }
    let (label, frame_hash, raw) = match &reference.state {
        reference::State::Restricted(s) => {
            let fock = reference
                .core
                .axpy(1., &provider.build_g(ctx, &s.density)?)?;
            let raw = operators::solve_rhf(
                ctx,
                &fock,
                &s.coefficients,
                s.n_occupied,
                provider,
                &dipoles,
            )?;
            let hash = content_hash(
                &(
                    "RHF",
                    matrix(&reference.overlap),
                    matrix(&reference.core),
                    matrix(&s.coefficients),
                    matrix(&s.density),
                    matrix(&fock),
                    s.n_occupied,
                ),
                ALGORITHM,
            )?
            .to_string();
            ("RHF", hash, raw)
        }
        reference::State::Unrestricted(s) => {
            let densities = [&s.alpha.density, &s.beta.density];
            let coefficients = [&s.alpha.coefficients, &s.beta.coefficients];
            let occupation = [s.alpha.n_occupied, s.beta.n_occupied];
            let fock = physical_focks(ctx, &reference.core, provider, densities)?;
            let raw = operators::solve_uhf(
                ctx,
                [&fock[0], &fock[1]],
                coefficients,
                occupation,
                provider,
                &dipoles,
            )?;
            let hash = content_hash(
                &(
                    "UHF",
                    matrix(&reference.overlap),
                    matrix(&reference.core),
                    coefficients.map(matrix),
                    densities.map(matrix),
                    [matrix(&fock[0]), matrix(&fock[1])],
                    occupation,
                ),
                ALGORITHM,
            )?
            .to_string();
            ("UHF", hash, raw)
        }
        reference::State::Rohf(s) => {
            let densities = [&s.density_alpha, &s.density_beta];
            let occupation = [s.occupation.alpha, s.occupation.beta];
            let fock = physical_focks(ctx, &reference.core, provider, densities)?;
            let raw = operators::solve_rohf(
                ctx,
                [&fock[0], &fock[1]],
                &s.coefficients,
                occupation,
                provider,
                &dipoles,
            )?;
            let hash = content_hash(
                &(
                    "ROHF",
                    matrix(&reference.overlap),
                    matrix(&reference.core),
                    matrix(&s.coefficients),
                    densities.map(matrix),
                    [matrix(&fock[0]), matrix(&fock[1])],
                    occupation,
                ),
                ALGORITHM,
            )?
            .to_string();
            ("ROHF", hash, raw)
        }
    };
    ctx.check_cancelled()?;
    let polarizability = summarize(&raw)?;
    Ok(Solved {
        reference: label,
        frame_hash,
        raw,
        polarizability,
    })
}

fn summarize(raw: &cphf::Response) -> Result<Polarizability> {
    let tensor_au = std::array::from_fn(|i| {
        std::array::from_fn(|j| 0.5 * (raw.tensor[i][j] + raw.tensor[j][i]))
    });
    let mut asymmetry = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            asymmetry = asymmetry.max((raw.tensor[i][j] - raw.tensor[j][i]).abs());
        }
    }
    let polarizability = Polarizability {
        tensor_au,
        field: 0.,
        asymmetry,
    };
    // Finite tensor entries alone do not ensure a finite trace or squared norm.
    // Refuse overflow rather than publishing JSON nulls for these f64 fields.
    if tensor_au.iter().flatten().any(|v| !v.is_finite())
        || !asymmetry.is_finite()
        || !polarizability.isotropic().is_finite()
        || !polarizability.anisotropy().is_finite()
    {
        return Err(QError::Numeric {
            operation: "retained-response".into(),
            message: "nonfinite response tensor, asymmetry or scalar summary".into(),
        });
    }
    Ok(polarizability)
}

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

fn matrix(m: &Matrix<f64>) -> (usize, usize, &[f64]) {
    (m.rows(), m.cols(), m.as_slice())
}

#[cfg(test)]
mod tests;
