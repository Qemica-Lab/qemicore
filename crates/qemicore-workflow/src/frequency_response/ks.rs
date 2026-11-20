//! Same-functional/grid nuclear KS reference and conservative pre-SCF admission.
use super::invalid;
use crate::molecular_response::KohnShamReference;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx, schema::job::JobSpec};
use qemicore_dft::{
    functional::Functional,
    grid::{GridSettings, MolecularGrid},
    molecular::Spin,
};
use qemicore_mol::Molecule;

pub(super) fn functional(spec: &JobSpec) -> Result<Box<dyn Functional>> {
    crate::execute::select_functional(spec, &mut Vec::new())?
        .map(|(_, f)| f)
        .ok_or_else(|| invalid("missing KS functional"))
}

pub(super) fn grid(spec: &JobSpec) -> Result<GridSettings> {
    crate::settings::resolve_grid(spec.engine.grid.as_ref())
}

pub(super) fn reference<'a>(
    ctx: &'a Ctx,
    spec: &JobSpec,
    mol: &'a Molecule,
    basis: &'a BasisSet,
    second: bool,
) -> Result<KohnShamReference<'a>> {
    let spin = if super::unrestricted(spec) {
        Spin::Unrestricted
    } else {
        Spin::Restricted
    };
    let f = functional(spec)?;
    let grid = MolecularGrid::build(ctx, mol, grid(spec)?)?;
    if second {
        KohnShamReference::new_second_order(ctx, mol, basis, f, grid, spin)
    } else {
        KohnShamReference::new(ctx, mol, basis, f, grid, spin)
    }
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("KS frequency workspace overflow"))
}

// Reuse the shape-only first-response bound, which includes the ordinary
// primary XC tables/reference and the extra native first-response owner.
// Add every second-order table and its constructor scratch, plus compact
// Hessian responses/output and mixed-integral scratch. Using sums rather than
// overlapping maxima deliberately overbounds both construction and evaluation.
pub(super) fn workspace_bytes(spec: &JobSpec, functions: usize, atoms: usize) -> Result<u64> {
    let base = crate::infrared_response::ks_workspace_bytes(spec, functions, atoms)?;
    let points = grid(spec)?.max_points(atoms)?;
    let extra = if functional(spec)?.needs_gradient() {
        qemicore_dft::basis_eval::third::workspace_bytes(functions, points)?
    } else {
        let table = (points as u64)
            .checked_mul(functions as u64)
            .and_then(|v| v.checked_mul(48))
            .ok_or_else(|| invalid("KS table overflow"))?;
        let scratch = (points.div_ceil(256) as u64)
            .checked_mul(16 * 1024)
            .ok_or_else(|| invalid("KS sampling overflow"))?;
        add(table.max(1 << 20), scratch.max(1 << 20))?
    };
    let hessian = qemicore_dft::molecular::hessian::OUTPUT_BYTES
        + qemicore_dft::molecular::hessian::WORKSPACE_BYTES
        + qemicore_ints::autodiff::second::WORKSPACE_BYTES;
    let primary = add(add(base, extra)?, hessian)?;
    // The parent owner, ordinary tables and output remain live during displaced
    // spectroscopy. A fresh first-order response owner, or a field SCF with its
    // value tables, fits the same first-order bound plus bounded native scratch.
    let spectra = if spec.engine.ir_step.is_some() || spec.engine.raman_step.is_some() {
        add(base, 64 << 20)?
    } else {
        0
    };
    add(
        add(primary, spectra)?,
        super::RETAINED_BYTES + 2 * super::factor_bytes(spec, functions),
    )
}

pub(super) fn field_workspace(spec: &JobSpec, functions: usize, atoms: usize) -> Result<u64> {
    add(
        crate::ks_response::memory(
            functions,
            atoms,
            grid(spec)?,
            functional(spec)?.needs_gradient(),
        )?
        .total()?,
        48 << 20,
    )
}
