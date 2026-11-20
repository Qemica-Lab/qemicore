//! Occupied–virtual integrals from a shared real two-electron operator.
//!
//! Symmetric transition-density probes retain the supplied interaction without
//! rebuilding an AO integral array. The caller owns basis/interaction identity
//! and reference orthonormality; this transform does not certify either.
use super::{OrbitalSet, OvOv};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, mean_field::TwoElectron, workspace::Reservation};

#[cfg(test)]
mod tests;

/// Transformation controls, independent of provider-owned input storage.
#[derive(Debug, Clone, Copy, Default)]
pub struct Settings {
    /// Additional transient provider allowance beyond eight basis matrices
    /// and 4096 metadata bytes. It cannot consume the transform's own region.
    pub provider_workspace_bytes: u64,
}

/// Read-only integral block whose output allocation stays charged until drop.
/// No ownership conversion silently detaches its memory reservation.
#[derive(Debug)]
pub struct Block<'a> {
    value: OvOv,
    _memory: Reservation<'a>,
}

impl Block<'_> {
    /// Borrow the usual occupied–virtual block for downstream contractions.
    pub fn view(&self) -> &OvOv {
        &self.value
    }
}

/// Peak simultaneous output, consumer scratch and provider allowance in bytes.
/// Each region is rounded up to at least one MiB. Only the output region stays
/// reserved after return. Input matrices and provider-owned storage are extra.
///
/// # Errors
/// Refuses invalid dimensions/occupation ranges and checked-size overflow.
pub fn workspace_bytes(
    bra: OrbitalSet<'_>,
    ket: OrbitalSet<'_>,
    settings: Settings,
) -> Result<u64> {
    let [output, scratch, provider] = regions(bra, ket, settings)?;
    output
        .checked_add(scratch)
        .and_then(|v| v.checked_add(provider))
        .ok_or_else(overflow)
}

fn shape(set: OrbitalSet<'_>) -> Result<(usize, usize)> {
    let c = set.coefficients;
    if c.rows() == 0
        || c.cols() == 0
        || c.cols() > c.rows()
        || set.active > set.occupied
        || set.occupied > c.cols()
    {
        return Err(invalid(
            "require 0 <= frozen <= occupied <= orbitals <= basis size, with nonempty frame",
        ));
    }
    Ok((set.occupied - set.active, c.cols() - set.occupied))
}

fn regions(bra: OrbitalSet<'_>, ket: OrbitalSet<'_>, settings: Settings) -> Result<[u64; 3]> {
    let (oa, va) = shape(bra)?;
    let (ob, vb) = shape(ket)?;
    if bra.coefficients.rows() != ket.coefficients.rows() {
        return Err(invalid(
            "bra and ket must use the same ordered basis dimension",
        ));
    }
    let count = [oa, va, ob, vb].into_iter().try_fold(1_u64, |v, n| {
        v.checked_mul(u64::try_from(n).map_err(|_| overflow())?)
            .ok_or_else(overflow)
    })?;
    let matrix = qemicore_tensor::operator::matrix_bytes::<f64>(bra.coefficients.rows())?;
    Ok([
        rounded(count.checked_mul(8))?,
        rounded(matrix.checked_mul(4).and_then(|v| v.checked_add(4096)))?,
        rounded(
            matrix
                .checked_mul(8)
                .and_then(|v| v.checked_add(4096))
                .and_then(|v| v.checked_add(settings.provider_workspace_bytes)),
        )?,
    ])
}

fn rounded(value: Option<u64>) -> Result<u64> {
    value
        .and_then(|v| v.max(1).checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

/// Transform the supplied interaction into `(i_bra a_bra | j_ket b_ket)`.
/// Frozen prefixes and empty occupied/virtual channels are supported. Only
/// symmetric (possibly indefinite) densities are sent to the provider.
/// This stores the requested `o_bra v_bra o_ket v_ket` block plus quadratic
/// scratch; it neither materializes full AO/MO integrals nor assumes positivity.
/// Arithmetic order is fixed; provider determinism remains its own contract.
///
/// # Errors
/// Refuses invalid/nonfinite frames, size overflow, insufficient memory,
/// cancellation, and nonfinite/nonsymmetric/wrong-shaped provider output.
/// Provider errors propagate without a partial block.
pub fn occupied_virtual_pair<'a>(
    ctx: &'a Ctx,
    interaction: &dyn TwoElectron<Value = f64>,
    bra: OrbitalSet<'_>,
    ket: OrbitalSet<'_>,
    settings: Settings,
) -> Result<Block<'a>> {
    ctx.check_cancelled()?;
    let [output, scratch, provider] = regions(bra, ket, settings)?;
    ctx.memory().check(workspace_bytes(bra, ket, settings)?)?;
    let memory = Reservation::new(ctx, output)?;
    let _scratch = Reservation::new(ctx, scratch.checked_add(provider).ok_or_else(overflow)?)?;
    finite(ctx, bra.coefficients.as_slice())?;
    finite(ctx, ket.coefficients.as_slice())?;
    let work = ctx
        .child("ao2mo/operator-provider")
        .with_memory_limit(provider);
    let (nocc, nvir) = shape(bra)?;
    let (nocc_ket, nvir_ket) = shape(ket)?;
    let mut value = OvOv {
        nocc,
        nvir,
        nocc_ket,
        nvir_ket,
        // regions() has checked this complete product in bytes against isize.
        data: vec![0.; nocc * nvir * nocc_ket * nvir_ket],
    };
    if !value.data.is_empty() {
        transform(ctx, &work, interaction, bra, ket, &mut value)?;
    }
    ctx.check_cancelled()?;
    Ok(Block {
        value,
        _memory: memory,
    })
}

fn transform(
    ctx: &Ctx,
    provider: &Ctx,
    interaction: &dyn TwoElectron<Value = f64>,
    bra: OrbitalSet<'_>,
    ket: OrbitalSet<'_>,
    out: &mut OvOv,
) -> Result<()> {
    let n = bra.coefficients.rows();
    let mut density = Matrix::square(n);
    let mut virtuals = Matrix::zeros(n, out.nvir);
    for a in 0..out.nvir {
        ctx.check_cancelled()?;
        for mu in 0..n {
            virtuals.set(mu, a, bra.coefficients.get(mu, bra.occupied + a));
        }
    }
    for j in 0..out.nocc_ket {
        for b in 0..out.nvir_ket {
            probe(ctx, &mut density, ket, ket.active + j, ket.occupied + b)?;
            let coulomb = interaction.build_j(provider, &density)?;
            check_coulomb(ctx, &coulomb, n)?;
            let applied = coulomb.matmul(&virtuals)?;
            finite(ctx, applied.as_slice())?;
            for i in 0..out.nocc {
                ctx.check_cancelled()?;
                for a in 0..out.nvir {
                    let mut integral = 0.;
                    for mu in 0..n {
                        integral += bra.coefficients.get(mu, bra.active + i) * applied.get(mu, a);
                    }
                    if !integral.is_finite() {
                        return Err(numeric("nonfinite transformed integral"));
                    }
                    out.data[((i * out.nvir + a) * out.nocc_ket + j) * out.nvir_ket + b] = integral;
                }
            }
        }
    }
    Ok(())
}

fn probe(ctx: &Ctx, p: &mut Matrix<f64>, ket: OrbitalSet<'_>, j: usize, b: usize) -> Result<()> {
    let c = ket.coefficients;
    for mu in 0..p.rows() {
        ctx.check_cancelled()?;
        for nu in 0..=mu {
            let value = 0.5 * c.get(mu, j) * c.get(nu, b) + 0.5 * c.get(mu, b) * c.get(nu, j);
            if !value.is_finite() {
                return Err(numeric("nonfinite transition density"));
            }
            p.set(mu, nu, value);
            p.set(nu, mu, value);
        }
    }
    Ok(())
}

fn check_coulomb(ctx: &Ctx, matrix: &Matrix<f64>, n: usize) -> Result<()> {
    if matrix.rows() != n || matrix.cols() != n {
        return Err(numeric("provider returned the wrong Coulomb matrix shape"));
    }
    finite(ctx, matrix.as_slice())?;
    let scale = matrix.max_abs().max(1.0);
    for i in 0..n {
        ctx.check_cancelled()?;
        for j in 0..i {
            if (matrix.get(i, j) / scale - matrix.get(j, i) / scale).abs() > 1e-10 {
                return Err(numeric("provider returned a nonsymmetric Coulomb matrix"));
            }
        }
    }
    Ok(())
}

fn finite(ctx: &Ctx, values: &[f64]) -> Result<()> {
    for chunk in values.chunks(4096) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(numeric("nonfinite frame or contraction"));
        }
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ao2mo.operator".into(),
        message: message.into(),
    }
}

fn numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "ao2mo/operator".into(),
        message: message.into(),
    }
}

fn overflow() -> QError {
    invalid("shared occupied-virtual workspace size overflow")
}
