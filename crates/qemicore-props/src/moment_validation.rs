//! Input and arithmetic boundaries for automatic electric moments.
use qemicore_basis::{BasisSet, view::GaussianBasis};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_mol::Molecule;

pub(crate) fn basis<'a>(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &'a BasisSet,
) -> Result<GaussianBasis<'a>> {
    ctx.check_cancelled()?;
    for atom in &mol.atoms {
        ctx.check_cancelled()?;
        atom.symbol()?;
        if [atom.position.x, atom.position.y, atom.position.z]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(QError::InvalidInput {
                field: "props.moments.geometry".into(),
                message: "expected finite nuclear coordinates".into(),
            });
        }
    }
    mol.validate()?;
    // Validate l before any Shell::size / BasisSet::n_functions call.
    GaussianBasis::new(ctx, basis)
}

pub(crate) fn finite(
    ctx: &Ctx,
    operation: &str,
    values: impl IntoIterator<Item = f64>,
) -> Result<()> {
    for (index, value) in values.into_iter().enumerate() {
        if index % 256 == 0 {
            ctx.check_cancelled()?;
        }
        if !value.is_finite() {
            return Err(QError::Numeric {
                operation: operation.into(),
                message: "nonfinite electric-moment input or arithmetic".into(),
            });
        }
    }
    ctx.check_cancelled()
}
