//! Owned scalar picture-changed molecular Bader populations and refinement.
//! The supplied total density and Hamiltonian must describe the same molecule.
//! No SCF solve, untransformed-AO fallback, normalization or spin observable.

use super::{
    BaderSpec, Ctx, Gaussian, Grid, Matrix, Molecule, Result, convergence, owned, source::Source,
};
use qemicore_common::schema::bader_convergence::BaderConvergenceSpec;
use qemicore_ints::relativistic::x2c::{MAX_AOS, MolecularHamiltonian};
use qemicore_props::x2c::density::Density;

/// Scalar total-density source, distinct from ordinary SCF AO-density sampling.
pub const DENSITY: &str = "sf-x2c-rkb-spin-summed/1";
/// Additional preparation ceiling. Native primitive expansion contains at most
/// 128 one-primitive shells; its sequential identity hashes fit this allowance.
/// Input matrices/Hamiltonian and caller output copies remain separately funded.
pub const PREPARATION_BYTES: u64 = 4 * 1024 * 1024;

/// Complete additional peak for preparation, sampling/refinement and owned output.
/// `functions` is the original contracted dimension; primitive sampling is
/// independently bounded by native MAX_AOS. No schedule is changed to fit memory.
///
/// # Errors
/// Refuses invalid molecular grids/controls, nonnative dimensions, overflow and
/// cancellation. Structural admission does not certify the density or geometry.
pub fn workspace_bytes(
    ctx: &Ctx,
    mol: &Molecule,
    functions: usize,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<u64> {
    ctx.check_cancelled()?;
    if !(1..=MAX_AOS).contains(&functions) {
        return Err(super::invalid(
            "X2C Bader requires 1..=128 contracted functions",
        ));
    }
    let sampling = convergence::job_workspace_bytes(ctx, mol, functions, initial, controls)?;
    sampling
        .max(PREPARATION_BYTES)
        .checked_add(owned::output_bytes(
            mol.len(),
            controls.map_or(0, |c| c.max_rounds),
        )?)
        .ok_or_else(|| super::invalid("X2C Bader peak overflow"))
}

/// Integrate the actual scalar picture-changed total density into owned basins.
/// Atomic charges require the unchanged all-maxima unique-radius association;
/// ambiguous, boundary and multiple maxima remain explicit and unassigned.
/// Optional refinement keeps every completed four-corner round and its true stop.
/// All spin fields are absent, including for open-shell supplied states. A scalar
/// alpha-minus-beta channel is not a four-component spin observable.
///
/// # Errors
/// Refuses mismatched atom/basis attachment, metric electron-count disagreement,
/// nonfinite/asymmetric density, negative total samples, native grid/size limits,
/// exhausted memory and cancellation (including stage-exit cancellation).
/// Neither geometry attachment nor finite matrix checks attest Hamiltonian
/// provenance, density representability or physical basis/charge accuracy.
pub fn charges(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
    density: &Matrix<f64>,
    initial: BaderSpec,
    controls: Option<BaderConvergenceSpec>,
) -> Result<owned::Owned> {
    ctx.check_cancelled()?;
    let functions = h.overlap.rows();
    ctx.memory()
        .check(workspace_bytes(ctx, mol, functions, initial, controls)?)?;
    let memory = ctx.reserve_memory(owned::output_bytes(
        mol.len(),
        controls.map_or(0, |c| c.max_rounds),
    )?)?;
    let primitive = h.expansion.basis();
    if primitive.shells.len() > MAX_AOS
        || primitive.shells.iter().any(|s| {
            s.exponents.len() != 1 || mol.atoms.get(s.atom).is_none_or(|a| a.position != s.center)
        })
    {
        return Err(super::invalid(
            "X2C Bader requires matching atom-attached native primitive expansion",
        ));
    }
    let gaussian = Gaussian::new(ctx, primitive)?;
    let sampler = Density::new(ctx, h, &gaussian, density)?;
    let expected = f64::from(mol.n_electrons()?);
    if (sampler.electron_count() - expected).abs() > 1e-7 * expected.max(1.) {
        return Err(super::invalid(
            "X2C density/metric electron count disagrees with the molecule",
        ));
    }
    let source = PictureChanged { sampler, functions };
    let value = match controls {
        Some(controls) => {
            let analysis = convergence::analyze_with(
                ctx,
                mol,
                functions,
                convergence::job_settings(initial, controls),
                |ctx, grid| super::assemble(ctx, mol, &source, initial, grid),
            )?;
            convergence::into_job(analysis, controls)
        }
        None => super::assemble(
            ctx,
            mol,
            &source,
            initial,
            &super::molecular_grid(ctx, mol, initial)?,
        )?,
    };
    ctx.check_cancelled()?;
    Ok(owned::Owned::from_parts(value, memory))
}

struct PictureChanged<'a> {
    sampler: Density<'a, Gaussian<'a>>,
    functions: usize,
}
impl Source for PictureChanged<'_> {
    fn functions(&self) -> usize {
        self.functions
    }
    fn label(&self) -> &'static str {
        DENSITY
    }
    fn has_spin(&self) -> bool {
        false
    }
    fn sample_total(&self, ctx: &Ctx, grid: &Grid, output: &mut [f64]) -> Result<()> {
        super::sample_with(ctx, grid, output, |ctx, positions, values| {
            self.sampler.density_into(ctx, positions, values)
        })
    }
    fn sample_spin(&self, _: &Ctx, _: &Grid, _: &mut [f64]) -> Result<()> {
        Err(super::invalid(
            "X2C scalar population does not supply a four-component spin observable",
        ))
    }
}
