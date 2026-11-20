//! Native Gaussian integral adapter for the shared one-body action interface.
use crate::{Derivative, IntegralEngine, OneElectronOperator};
use qemicore_basis::view::GaussianBasis;
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash};
use qemicore_mol::Molecule;
use qemicore_tensor::{
    dense::Matrix,
    operator::{self, OneBody},
    workspace::Reservation,
};

/// One value-order molecular operator in a validated native Gaussian basis.
/// Matrix construction calls the supplied integral engine directly, preserving
/// existing arithmetic. Application currently materializes one Gaussian matrix;
/// unlike plane waves, this adapter makes no matrix-free performance claim.
/// Nuclear/field parameters belong to the molecule/operator, not the basis hash.
pub struct MolecularOperator<'a> {
    basis: GaussianBasis<'a>,
    molecule: &'a Molecule,
    engine: &'a dyn IntegralEngine,
    operator: OneElectronOperator,
}

impl<'a> MolecularOperator<'a> {
    /// Borrow validated basis data and select an operator. Construction does no
    /// integral work. Unsupported operator requests are refused on evaluation.
    #[must_use]
    pub fn new(
        basis: GaussianBasis<'a>,
        molecule: &'a Molecule,
        engine: &'a dyn IntegralEngine,
        operator: OneElectronOperator,
    ) -> Self {
        Self {
            basis,
            molecule,
            engine,
            operator,
        }
    }
}

impl OneBody for MolecularOperator<'_> {
    type Value = f64;
    fn dimension(&self) -> usize {
        self.basis.dimension()
    }
    fn basis_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        self.basis.content_hash(ctx)
    }

    fn apply(&self, ctx: &Ctx, input: &[f64], output: &mut [f64]) -> Result<()> {
        operator::validate_vectors(ctx, self.dimension(), input, output)?;
        let matrix = self.matrix(ctx)?;
        let _matrix = Reservation::new(ctx, operator::matrix_bytes::<f64>(self.dimension())?)?;
        operator::dense_apply(ctx, &matrix, input, output)
    }

    fn matrix(&self, ctx: &Ctx) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        self.operator.validate()?;
        ctx.memory()
            .check(operator::matrix_bytes::<f64>(self.dimension())?)?;
        let matrix = self.engine.one_electron(
            ctx,
            self.molecule,
            self.basis.as_basis_set(),
            self.operator,
            Derivative::Value,
        )?;
        if matrix.rows() != self.dimension() || matrix.cols() != self.dimension() {
            return Err(numeric(
                "integral engine returned the wrong operator dimension",
            ));
        }
        for chunk in matrix.as_slice().chunks(256) {
            ctx.check_cancelled()?;
            if chunk.iter().any(|v| !v.is_finite()) {
                return Err(numeric("nonfinite integral matrix"));
            }
        }
        ctx.check_cancelled()?;
        Ok(matrix)
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "molecular one-body operator".into(),
        message: message.into(),
    }
}
