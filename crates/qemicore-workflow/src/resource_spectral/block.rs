//! Multi-root result assembly and exact cache-shape guards.
use super::{
    Ctx, DoubleFactorized, Result, SectorSolverOptions, SectorStop, SpectralInfo, SpectralStop,
    materialize, sector,
};
use qemicore_common::schema::spectral::{SpectralRootInfo, SpectralRootsInfo};

pub(super) const METHOD: &str = "native-fixed-h-spectral-block-ritz/1";
pub(super) const MODEL: &str = "Native block residual-subspace Ritz diagnostic at fixed normal-ordered h over the actual full/active resource factors. The requested states are orthogonal and sorted by measured electronic energy; no spin or spectroscopic state assignment is inferred. All requested Ritz vectors are retained at restart and each residual is freshly evaluated. The deterministic cosine starting columns and a converged residual can miss a lower invariant eigenspace, so root ordering is only within the searched subspace. Primary scalar energy/residual fields describe the first state; stop describes all requested states. Nuclear and folded-core constants are restored once. This is not the fixed-T-prime quantum encoding, an SCF-energy replacement, a root derivative, a global-lowest-state certificate or a physical/roundoff error budget. No external solver is used.";

pub(super) fn estimate(
    ctx: &Ctx,
    sector: &sector::SpectralSector<'_, '_>,
    factors: &DoubleFactorized<'_>,
    shape: (usize, usize, f64, f64),
    threshold: f64,
    options: SectorSolverOptions,
    roots: usize,
) -> Result<SpectralInfo> {
    let (orbitals, electrons, nuclear, core) = shape;
    let block = sector.lowest_ritz_pairs(ctx, &options, roots, None)?;
    let first = &block.roots[0];
    Ok(SpectralInfo {
        roots: Some(SpectralRootsInfo {
            method: sector::block::METHOD.into(),
            states: block
                .roots
                .iter()
                .map(|r| SpectralRootInfo {
                    electronic_energy_ha: r.electronic_energy,
                    total_energy_ha: r.energy,
                    residual_norm_ha: r.residual_norm_ha,
                })
                .collect(),
            orthogonality_error: block.orthogonality_error,
            coordinate_completions: block.coordinate_completions,
        }),
        method: METHOD.into(),
        settings: materialize(options, roots),
        orbitals,
        alpha_electrons: electrons / 2,
        beta_electrons: electrons / 2,
        determinants: sector.determinants().len(),
        factor_threshold: threshold,
        factor_rank: factors.summary().rank,
        factor_eigenvectors: factors.summary().eigenvectors,
        electronic_energy_ha: first.electronic_energy,
        total_energy_ha: first.energy,
        residual_norm_ha: first.residual_norm_ha,
        nuclear_repulsion_ha: nuclear,
        core_energy_ha: core,
        iterations: block.iterations,
        operator_applications: block.operator_applications,
        restarts: block.restarts,
        subspace_dimension: block.subspace_dimension,
        full_sector_subspace: block.full_sector_subspace,
        stop: match block.stop {
            SectorStop::ResidualConverged => SpectralStop::ResidualConverged,
            SectorStop::IterationLimit => SpectralStop::IterationLimit,
            SectorStop::SubspaceExhausted => SpectralStop::SubspaceExhausted,
        },
        model: MODEL.into(),
    })
}

pub(super) fn is_current(
    info: &SpectralInfo,
    options: SectorSolverOptions,
    roots: usize,
    retained: bool,
) -> bool {
    let Some(block) = info.roots.as_ref() else {
        return false;
    };
    if block.states.len() != roots || roots < 2 {
        return false;
    }
    let first = &block.states[0];
    let reached = block
        .states
        .iter()
        .all(|r| r.residual_norm_ha <= options.residual_tolerance_ha);
    info.method == METHOD
        && info.model == super::diagnostic_model(roots, retained)
        && block.method == sector::block::METHOD
        && roots <= info.subspace_dimension
        && block.orthogonality_error.is_finite()
        && (0.0..=1e-8).contains(&block.orthogonality_error)
        && block.coordinate_completions < info.iterations
        && info
            .iterations
            .checked_add(1)
            .and_then(|v| v.checked_mul(roots))
            .is_some_and(|v| info.operator_applications >= v)
        && info
            .iterations
            .checked_mul(roots)
            .and_then(|v| v.checked_mul(2))
            .is_some_and(|v| info.operator_applications <= v)
        && first.electronic_energy_ha.to_bits() == info.electronic_energy_ha.to_bits()
        && first.total_energy_ha.to_bits() == info.total_energy_ha.to_bits()
        && first.residual_norm_ha.to_bits() == info.residual_norm_ha.to_bits()
        && (info.stop == SpectralStop::ResidualConverged) == reached
        && block.states.iter().all(|r| {
            r.electronic_energy_ha.is_finite()
                && r.total_energy_ha.is_finite()
                && r.residual_norm_ha.is_finite()
                && r.residual_norm_ha >= 0.
                && r.total_energy_ha.to_bits()
                    == (r.electronic_energy_ha + (info.nuclear_repulsion_ha + info.core_energy_ha))
                        .to_bits()
        })
        && block
            .states
            .windows(2)
            .all(|r| r[0].electronic_energy_ha <= r[1].electronic_energy_ha)
}
