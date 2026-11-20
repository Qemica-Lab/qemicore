//! Static dipole polarizability of a def2 ECP-RKS/UKS reference.
//!
//! The same perturbation as the Hartree–Fock response of the parent module:
//! a uniform field couples to the explicit valence electrons only, the
//! potentials do not depend on it and the effective ions drop out of the
//! second derivative. The orbital Hessian is the Kohn–Sham one: Coulomb, the
//! functional's fraction of exact exchange and the valence
//! exchange-correlation kernel, on the general model attraction. The
//! response is solved by the shared coupled-perturbed Kohn–Sham solver
//! ([`qemicore_scf::cpks::operators`]) with the job's own functional sampled
//! on the job's own molecular grid: the same points, weights and functional
//! the reference was converged with, rebuilt here because the energy job does
//! not keep them. The rebuilt Fock matrices must give back the reported
//! energy before the solve starts.
//!
//! The kernel is that of the valence density alone, as the energy is: no
//! core-density correction enters either. This route exists for the def2
//! pairs only; the paired LANL2DZ route keeps refusing the Kohn–Sham
//! polarizability.
use super::{
    ENERGY_CONSISTENCY, block, contract, core_matrix, integrals, matrices_bytes, mismatch, overflow,
};
use qemicore_basis::ecp_library::PairedBasis;
use qemicore_common::{
    Result,
    ctx::Ctx,
    schema::{ecp::EcpPolarizability, job::JobSpec},
};
use qemicore_dft::{
    basis_eval::{self, Gaussian},
    grid::MolecularGrid,
    xc::{XcPotential, sampled},
};
use qemicore_ints::MdEngine;
use qemicore_props::ecp;
use qemicore_scf::{
    cpks::operators,
    model::ks::{KohnSham, Spin},
};
use qemicore_tensor::{mean_field::TwoElectron, workspace::Reservation};

/// The response solver of a Kohn–Sham tensor, as the result names it.
pub(crate) const ALGORITHM: &str = "general-ecp-valence-static-cpks-gmres/1";

/// The sampled-table allowance beyond the basis values, as the energy job
/// prices it ([`qemicore_dft::ecp::general::work_plan`]).
fn sampling_extra(ctx: &Ctx, pair: &PairedBasis, points: usize) -> Result<u64> {
    let n = pair.basis().n_functions() as u64;
    let table = n
        .checked_mul(points as u64)
        .and_then(|v| v.checked_mul(32))
        .ok_or_else(overflow)?;
    Ok(basis_eval::workspace_bytes(ctx, pair.basis(), points, true)?.saturating_sub(table))
}

/// What the Kohn–Sham response holds beyond the parent's quote: the grid
/// geometry, the sampled tables and their sampling scratch, and the shared
/// solver with the kernel's own response workspace.
pub(super) fn extra_bytes(ctx: &Ctx, spec: &JobSpec, pair: &PairedBasis) -> Result<u64> {
    let (mol, basis) = (pair.molecule(), pair.basis());
    let grid = crate::ecp::ks::grid(spec)?;
    let points = grid.pruned_points(mol)?;
    let n = basis.n_functions();
    let grid_bytes = 128_u64
        .checked_mul(points as u64)
        .and_then(|b| b.checked_add(1 << 20))
        .ok_or_else(overflow)?;
    let kernel = sampled::Integrator::<f64>::estimate_workspace_bytes(n, points, false)?;
    [
        grid_bytes,
        sampled::storage_bytes(n, points, true)?,
        sampled::sampling_workspace_bytes(n, points, true, sampling_extra(ctx, pair, points)?)?,
        operators::workspace_bytes(n, 3, kernel, 0)?,
        kernel,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .filter(|&n| isize::try_from(n).is_ok())
    .ok_or_else(overflow)
}

/// Rebuild the reference's Fock matrices with its own functional and grid,
/// check them against the reported energy and solve the three directions.
pub(super) fn solve(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    state: &KohnSham<'_>,
    reported_energy: f64,
) -> Result<EcpPolarizability> {
    let (mol, basis) = (pair.molecule(), pair.basis());
    let functions = basis.n_functions();
    let model = &state.model().hamiltonian;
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
    // The functional on the job's grid, built as the energy job built it.
    let grid = crate::ecp::ks::grid(spec)?;
    let (_, functional) = crate::ecp::ks::functional(spec)?;
    let xc = {
        let points = MolecularGrid::build(ctx, mol, grid)?;
        let gaussian = Gaussian::new(ctx, basis)?;
        let extra = sampling_extra(ctx, pair, grid.pruned_points(mol)?)?;
        sampled::Integrator::new(
            ctx,
            functional,
            &gaussian,
            &points.points,
            &points.weights,
            extra,
        )?
    };
    ctx.check_cancelled()?;
    let (alpha, beta) = (state.alpha(), state.beta());
    let (ja, ka, jb, kb) = eri.build_jk_pair(ctx, &alpha.density, &beta.density)?;
    let exchange = xc.exact_exchange();
    let coulomb = core.axpy(1., &ja.axpy(1., &jb)?)?;
    let mean = [coulomb.axpy(-exchange, &ka)?, coulomb.axpy(-exchange, &kb)?];
    let evaluated = xc.evaluate(ctx, &alpha.density, &beta.density)?;
    let potential = match evaluated.potential {
        XcPotential::Same(v) => [v.clone(), v],
        XcPotential::PerSpin { alpha, beta } => [alpha, beta],
    };
    // ½ Σ_σ Tr[P_σ (h + F_σ − V_xc,σ)] + E_xc: the valence electronic energy.
    let energy = 0.5
        * (contract(&alpha.density, &core.axpy(1., &mean[0])?)
            + contract(&beta.density, &core.axpy(1., &mean[1])?))
        + evaluated.energy;
    let fock = [
        mean[0].axpy(1., &potential[0])?,
        mean[1].axpy(1., &potential[1])?,
    ];
    let reference_energy_change = (energy + model.nuclear_repulsion - reported_energy).abs();
    if !reference_energy_change.is_finite() || reference_energy_change > ENERGY_CONSISTENCY {
        return Err(mismatch(
            "the Kohn-Sham Fock operator rebuilt for the response does not reproduce the converged reference energy",
        ));
    }
    ctx.check_cancelled()?;
    let interaction = operators::Interaction {
        operator: &eri as &dyn TwoElectron<Value = f64>,
        extra_workspace_bytes: 0,
    };
    let (label, raw) = if state.spin() == Spin::Restricted {
        let raw = operators::solve_rks(
            ctx,
            &fock[0],
            &alpha.coefficients,
            alpha.n_occupied,
            interaction,
            &field.position,
            &xc,
        )?;
        ("RKS", raw)
    } else {
        let raw = operators::solve_uks(
            ctx,
            [&fock[0], &fock[1]],
            [&alpha.coefficients, &beta.coefficients],
            [alpha.n_occupied, beta.n_occupied],
            interaction,
            &field.position,
            &xc,
        )?;
        ("UKS", raw)
    };
    ctx.check_cancelled()?;
    // `block` holds the solve to the CPHF tolerance, which is the CPKS one.
    block(
        pair,
        &field.origin,
        label,
        &raw,
        reference_energy_change,
        ALGORITHM,
    )
}
