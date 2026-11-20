//! Matrix-free metric and kinetic actions for the native Gamma basis.
use super::PlaneWaves;
use qemicore_common::{Result, ctx::Ctx, hash::ContentHash};
use qemicore_tensor::{
    basis::Basis,
    complex::Complex,
    operator::{self, OneBody},
};

/// Borrowed identity metric or free kinetic operator. The basis retains its
/// mode storage reservation; applying this view allocates nothing. Explicit
/// dense materialization uses the shared, separately budgeted default path.
#[derive(Debug)]
pub struct PlaneWaveOperator<'a, 'ctx> {
    basis: &'a PlaneWaves<'ctx>,
    kinetic: bool,
}

impl<'a, 'ctx> PlaneWaveOperator<'a, 'ctx> {
    pub(super) fn new(basis: &'a PlaneWaves<'ctx>, kinetic: bool) -> Self {
        Self { basis, kinetic }
    }
}

impl OneBody for PlaneWaveOperator<'_, '_> {
    type Value = Complex;
    fn dimension(&self) -> usize {
        self.basis.dimension()
    }
    fn basis_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        self.basis.content_hash(ctx)
    }
    fn apply(&self, ctx: &Ctx, input: &[Complex], output: &mut [Complex]) -> Result<()> {
        operator::validate_vectors(ctx, self.dimension(), input, output)?;
        if self.kinetic {
            operator::diagonal_apply(ctx, input, output, |i| {
                self.basis
                    .kinetic_energy(i)
                    .map(|e| Complex::real(e.as_hartree()))
            })
        } else {
            output.copy_from_slice(input);
            ctx.check_cancelled()
        }
    }
}
