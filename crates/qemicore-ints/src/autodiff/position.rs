//! Native position integrals and nuclear-direction tangents about fixed zero.
//! Kept separate from Fock assembly so energy-only response pays no dipole cost.

use super::{invalid, md, validate};
use crate::Axis;
use qemicore_basis::BasisSet;
use qemicore_common::{Result, ctx::Ctx};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, dual::Dual, workspace::Reservation};

/// Retained three dual matrices, at most 32 by 32, including metadata.
pub const OUTPUT_BYTES: u64 = 1 << 20;
/// Conservative shell-pair scratch for s/p/d with at most 12 primitives.
pub const WORKSPACE_BYTES: u64 = 1 << 20;

/// Position-operator values (Bohr) and tangents (per Bohr of displacement).
#[derive(Debug)]
pub struct Position<'a> {
    /// X/Y/Z about the fixed coordinate origin, without electronic minus sign.
    pub axes: [Matrix<Dual>; 3],
    _memory: Reservation<'a>,
}

/// Evaluate native position kernels with moving basis centers, without SCF.
///
/// Seeds are dimensionless Cartesian directions in input atom order. Exponents,
/// contractions and topology remain fixed; the origin is not translated.
/// Shell enumeration and symmetric scatter match the native value engine.
///
/// # Errors
/// Inherits [`super::validate`] bounded AD domain; refuses malformed/nonfinite
/// seeds, nonfinite results, cancellation and insufficient memory. Returned
/// matrix storage remains charged until drop; scratch is released on return.
pub fn assemble<'a>(
    ctx: &'a Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    direction: &[[f64; 3]],
) -> Result<Position<'a>> {
    ctx.check_cancelled()?;
    validate(mol, basis)?;
    if direction.len() != mol.len() || direction.iter().flatten().any(|x| !x.is_finite()) {
        return Err(invalid(
            "one finite Cartesian direction is required per atom",
        ));
    }
    let memory = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _scratch = Reservation::new(ctx, WORKSPACE_BYTES)?;
    let n = basis.n_functions();
    let mut axes = std::array::from_fn(|_| Matrix::<Dual>::zeros(n, n));
    let positions: Vec<_> = mol
        .atoms
        .iter()
        .zip(direction)
        .map(|(atom, seed)| {
            let p = [atom.position.x, atom.position.y, atom.position.z];
            [0, 1, 2].map(|d| Dual {
                value: p[d],
                derivative: seed[d],
            })
        })
        .collect();
    let offsets = basis.shell_offsets();
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate().take(i + 1) {
            for axis in Axis::ALL {
                ctx.check_cancelled()?;
                let block = md::dipole_at(si, sj, positions[si.atom], positions[sj.atom], axis);
                for mu in 0..si.size() {
                    for nu in 0..sj.size() {
                        let value = block[mu * sj.size() + nu];
                        if !value.value.is_finite() || !value.derivative.is_finite() {
                            return Err(invalid("nonfinite position integral value or derivative"));
                        }
                        let (a, b) = (offsets[i] + mu, offsets[j] + nu);
                        axes[axis.index()].set(a, b, value);
                        axes[axis.index()].set(b, a, value);
                    }
                }
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(Position {
        axes,
        _memory: memory,
    })
}

#[cfg(test)]
mod tests;
