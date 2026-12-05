use super::{CalcResult, Molecule, QError, Result, inconsistent};
use qemicore_common::{
    hash::content_hash,
    schema::{
        ecp::{EcpEvaluation, EcpOptimization},
        interaction_optimization::Cycle,
    },
};

fn geometry(mol: &Molecule) -> Vec<[f64; 3]> {
    mol.atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

pub(super) fn evaluation(mol: &Molecule, result: &CalcResult) -> Result<EcpEvaluation> {
    Ok(EcpEvaluation {
        geometry: geometry(mol),
        energy: result.energy.total,
        gradient: result
            .gradient
            .as_ref()
            .ok_or_else(inconsistent)?
            .components
            .clone(),
        diagnostics_hash: content_hash(
            &(&result.ecp, &result.diag, &result.unc),
            "paired-ecp-trial/1",
        )?
        .to_string(),
    })
}

pub(super) fn attach(
    start: &Molecule,
    optimized: &qemicore_opt::Optimized,
    constraints: &qemicore_opt::Constraints,
    settings: qemicore_opt::Settings,
    evaluations: Vec<EcpEvaluation>,
    final_evaluation: EcpEvaluation,
    convention: &'static str,
    result: &mut CalcResult,
) -> Result<()> {
    let first = evaluations.first().ok_or_else(inconsistent)?;
    let mut accepted = 0;
    let mut cycles = Vec::with_capacity(optimized.cycles.len());
    for c in &optimized.cycles {
        // The cycle's last evaluation is the accepted one. A rejected step
        // retried at the same geometry was not evaluated again, so the count
        // is the optimizer's and not `rejected + 1`.
        accepted += c.evaluations;
        let row = evaluations.get(accepted).ok_or_else(inconsistent)?;
        if row.energy.to_bits() != c.energy.to_bits() {
            return Err(inconsistent());
        }
        cycles.push(Cycle {
            accepted,
            energy: c.energy,
            energy_change: c.energy_change,
            max_force: c.max_force,
            rms_force: c.rms_force,
            max_displacement: c.max_displacement,
            rms_displacement: c.rms_displacement,
            trust_radius: c.trust_radius,
            rejected: c.rejected,
            hessian_updated: c.hessian_updated,
        });
    }
    if accepted + 1 != evaluations.len()
        || content_hash(&evaluations[accepted], "paired-ecp-evaluation/1")?
            != content_hash(&final_evaluation, "paired-ecp-evaluation/1")?
        || optimized.energy.to_bits() != final_evaluation.energy.to_bits()
        || optimized.gradient.len() != final_evaluation.gradient.len()
        || optimized
            .gradient
            .iter()
            .flatten()
            .zip(final_evaluation.gradient.iter().flatten())
            .any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(inconsistent());
    }
    let mut block = crate::execute::optimization_block(optimized, "minimum", constraints, None)?;
    block.initial_energy = first.energy;
    if !optimized.converged {
        result.error = Some(QError::OptNoConvergence {
            cycles: u32::try_from(optimized.cycles.len()).map_err(|_| inconsistent())?,
            max_force: optimized.max_force,
            force_threshold: settings.max_force,
            max_displacement: block.max_displacement,
            displacement_threshold: settings.max_displacement,
        });
    }
    result.opt = Some(block);
    if optimized.converged
        && let Some(term) = crate::execute::geometry_residue(optimized.residual_energy)
    {
        result.unc.push(term);
    }
    result.ecp.as_mut().ok_or_else(inconsistent)?.optimization = Some(EcpOptimization {
        convention: convention.into(),
        requested_geometry: geometry(start),
        evaluations,
        cycles,
        final_evaluation,
        residual_energy: optimized.converged.then_some(optimized.residual_energy),
        minimum_verified: false,
        verification: None,
    });
    Ok(())
}
