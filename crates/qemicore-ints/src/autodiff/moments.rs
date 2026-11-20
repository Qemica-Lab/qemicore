//! Native Cartesian moment matrices and first nuclear/origin tangents.
use super::{invalid, md, validate};
use crate::MAX_CARTESIAN_MOMENT_RANK;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

/// Retained dual matrix and metadata, at most 32 by 32.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Bounded s/p/d shell-pair, centre, offset and Hermite moment scratch.
pub const WORKSPACE_BYTES: u64 = 1 << 20;

/// A single Cartesian moment with storage charged until this value is dropped.
/// Its matrix cannot be moved out separately from the accounting owner.
///
/// ```compile_fail
/// use qemicore_common::ctx::Ctx;
/// use qemicore_ints::autodiff::moments;
/// use qemicore_mol::Point;
/// let mol = qemicore_mol::io::xyz::parse("He 0 0 0", 0, 1).unwrap();
/// let basis = qemicore_basis::BasisSet::build("STO-3G", &mol).unwrap();
/// let result = {
///     let ctx = Ctx::new();
///     moments::assemble(&ctx, &mol, &basis, [2, 0, 0],
///         Point::bohr(0., 0., 0.), &[[0.; 3]], [0.; 3]).unwrap()
/// };
/// let _ = result.matrix(); // The accounting context cannot already be dropped.
/// ```
#[derive(Debug)]
pub struct Moment<'a> {
    matrix: Matrix<Dual>,
    _memory: Reservation<'a>,
}

impl Moment<'_> {
    /// Integral values in Bohr^rank, derivatives in Bohr^(rank-1).
    /// Borrowing preserves the returned storage's accounting lifetime.
    pub fn matrix(&self) -> &Matrix<Dual> {
        &self.matrix
    }
}

/// Assemble `⟨mu|(r-origin)^powers|nu⟩` with moving basis centres and origin.
///
/// Nuclear/origin directions are dimensionless; coefficients and exponents
/// stay fixed. Rank zero is the overlap. Higher ranks are bounded by twelve.
/// This does not obtain a density response or invoke an SCF calculation.
///
/// # Errors
/// Inherits the bounded domain of [`super::validate`]. Refuses invalid ranks,
/// origins or seeds, nonfinite value/tangent arithmetic, insufficient retained
/// or scratch storage, and cancellation. No partial matrix escapes.
pub fn assemble<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    powers: [u8; 3],
    origin: Point,
    direction: &[[f64; 3]],
    origin_direction: [f64; 3],
) -> Result<Moment<'a>> {
    ctx.check_cancelled()?;
    mol.validate()?;
    validate(mol, basis)?;
    if powers.into_iter().map(u16::from).sum::<u16>() > u16::from(MAX_CARTESIAN_MOMENT_RANK)
        || direction.len() != mol.len()
        || direction.iter().flatten().any(|v| !v.is_finite())
        || [origin.x, origin.y, origin.z]
            .iter()
            .any(|v| !v.is_finite())
        || origin_direction.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "moment rank, origin and atom/origin directions must be valid and finite",
        ));
    }
    let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let o = [origin.x, origin.y, origin.z];
    let origin = [0, 1, 2].map(|d| Dual {
        value: o[d],
        derivative: origin_direction[d],
    });
    let mut centres = Vec::with_capacity(mol.len());
    for (atom, seed) in mol.atoms.iter().zip(direction) {
        let r = [atom.position.x, atom.position.y, atom.position.z];
        let centre = [0, 1, 2].map(|d| Dual {
            value: r[d],
            derivative: seed[d],
        });
        centres.push(centre);
    }
    let n = basis.n_functions();
    let mut matrix = Matrix::<Dual>::zeros(n, n);
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
            ctx.check_cancelled()?;
            let block = md::moment_at(si, sj, centres[si.atom], centres[sj.atom], powers, origin);
            for mu in 0..si.size() {
                for nu in 0..sj.size() {
                    let v = block[mu * sj.size() + nu];
                    if !v.value.is_finite() || !v.derivative.is_finite() {
                        return Err(invalid("nonfinite moment value or derivative"));
                    }
                    let (a, b) = (offsets[i] + mu, offsets[j] + nu);
                    matrix.set(a, b, v);
                    matrix.set(b, a, v);
                }
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(Moment {
        matrix,
        _memory: memory,
    })
}

#[cfg(test)]
mod tests;
