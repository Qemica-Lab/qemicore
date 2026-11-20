//! Explicit primitive expansion of a contracted basis, with its AO mapping.
//!
//! Normalization stays in [`Shell::new`]. If `phi_c = phi_u C`, the returned
//! matrix C maps contracted coefficients into the normalized primitive basis;
//! operators transform as `A_c = C^T A_u C`. Exact shared exponents are merged,
//! never rounded. Input shell/component order is preserved in C's columns.

use std::collections::BTreeMap;

use crate::{BasisSet, Shell};
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, reduce::sum, workspace::Reservation};

/// Primitive basis and the exact algebraic mapping back to the supplied AOs.
/// Fields are read-only so the basis and mapping cannot drift independently.
#[derive(Debug)]
pub struct Decontracted<'ctx> {
    basis: BasisSet,
    transformation: Matrix<f64>,
    _metadata: Reservation<'ctx>,
    _matrix: Reservation<'ctx>,
}

impl Decontracted<'_> {
    /// Normalized single-primitive shells, in first-encounter order.
    pub fn basis(&self) -> &BasisSet {
        &self.basis
    }

    /// Primitive-AO rows × original-AO columns, column-major.
    pub fn transformation(&self) -> &Matrix<f64> {
        &self.transformation
    }
}

type Key = (usize, [u64; 3], u32, u64);

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.decontraction".into(),
        message: message.into(),
    }
}

fn key(shell: &Shell, exponent: f64) -> Key {
    let p = shell.center;
    let center = [p.x, p.y, p.z].map(|x| if x == 0.0 { 0 } else { x.to_bits() });
    (shell.atom, center, shell.l, exponent.to_bits())
}

/// Expand a basis without renormalizing or changing any original contraction.
///
/// Exact shared `(atom, centre, l, exponent)` primitives are coalesced. If a
/// shared primitive occurs in both Cartesian and pure shells, its expanded
/// representation is Cartesian and pure columns use the existing harmonic
/// transform. Zero-weight primitives are omitted; close exponents are NOT merged.
///
/// # Errors
/// Requires `max_functions` in 1..=4096, bounding BOTH original and expanded AO
/// counts. Accepts l<=6, 1..=128 primitives per shell, finite exponents in
/// [1e-6,1e6], coefficient magnitudes <=1e100 and coordinates within ±1e6 Bohr.
/// Refuses malformed/zero contractions, nonfinite mappings, cancellation and
/// insufficient memory. No rank pruning, basis suitability or molecule/atom
/// attachment validation is performed here; the consuming engine must do that.
pub fn decontract<'ctx>(
    ctx: &'ctx Ctx,
    basis: &BasisSet,
    max_functions: usize,
) -> Result<Decontracted<'ctx>> {
    ctx.check_cancelled()?;
    validate(basis, max_functions)?;
    // Covers the shell/key metadata, coefficients, offsets and bounded scratch
    // retained alongside the mapping. Array admission follows the actual size.
    let metadata = Reservation::new(ctx, (max_functions as u64 * 1024).max(1 << 20))?;
    let (primitive, indices) = primitives(ctx, basis, max_functions)?;
    let n = primitive.n_functions();
    let nc = basis.n_functions();
    let matrix = Reservation::new(ctx, ((n * nc * 8) as u64).max(1 << 20))?;
    let mut transformation = Matrix::zeros(n, nc);
    let offsets = primitive.shell_offsets();
    let mut column = 0;
    for source in &basis.shells {
        ctx.check_cancelled()?;
        fill_columns(
            source,
            &primitive,
            &indices,
            &offsets,
            column,
            &mut transformation,
        )?;
        column += source.size();
    }
    if !transformation.all_finite()
        || (0..nc).any(|j| transformation.column(j).iter().all(|&x| x == 0.0))
    {
        return Err(invalid(
            "the primitive mapping is nonfinite or has a zero contraction",
        ));
    }
    ctx.check_cancelled()?;
    Ok(Decontracted {
        basis: primitive,
        transformation,
        _metadata: metadata,
        _matrix: matrix,
    })
}

fn validate(basis: &BasisSet, limit: usize) -> Result<()> {
    if !(1..=4096).contains(&limit)
        || basis.shells.is_empty()
        || basis.shells.len() > limit
        || basis.name.len() > 4096
    {
        return Err(invalid(
            "require 1..=4096 allowed functions, nonempty bounded shells and a basis name of at most 4096 bytes",
        ));
    }
    for s in &basis.shells {
        if s.l > 6
            || s.exponents.is_empty()
            || s.exponents.len() > 128
            || s.exponents.len() != s.coefficients.len()
            || s.exponents
                .iter()
                .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
            || s.coefficients
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e100)
            || [s.center.x, s.center.y, s.center.z]
                .iter()
                .any(|x| !x.is_finite() || x.abs() > 1e6)
        {
            return Err(invalid(
                "malformed shell or exponents/coefficients/coordinates exceed the supported domain",
            ));
        }
    }
    if basis.n_functions() > limit {
        return Err(invalid("original AO count exceeds max_functions"));
    }
    Ok(())
}

fn primitives(
    ctx: &Ctx,
    basis: &BasisSet,
    limit: usize,
) -> Result<(BasisSet, BTreeMap<Key, usize>)> {
    let mut shells: Vec<Shell> = Vec::new();
    let mut indices = BTreeMap::new();
    let mut functions = 0;
    for source in &basis.shells {
        ctx.check_cancelled()?;
        for (&exponent, &coefficient) in source.exponents.iter().zip(&source.coefficients) {
            if coefficient == 0.0 {
                continue;
            }
            let k = key(source, exponent);
            if let Some(&index) = indices.get(&k) {
                let shell: &mut Shell = &mut shells[index];
                if shell.pure && !source.pure {
                    functions += shell.cart_size() - shell.size();
                    shell.pure = false;
                }
            } else {
                let mut shell =
                    Shell::new(source.l, vec![exponent], &[1.0], source.center, source.atom)?;
                shell.pure = source.pure && source.l > 1;
                functions += shell.size();
                if functions > limit {
                    return Err(invalid("expanded AO count exceeds max_functions"));
                }
                indices.insert(k, shells.len());
                shells.push(shell);
            }
            if functions > limit {
                return Err(invalid("expanded AO count exceeds max_functions"));
            }
        }
    }
    Ok((
        BasisSet {
            name: basis.name.clone(),
            shells,
        },
        indices,
    ))
}

fn fill_columns(
    source: &Shell,
    primitive: &BasisSet,
    indices: &BTreeMap<Key, usize>,
    offsets: &[usize],
    column: usize,
    out: &mut Matrix<f64>,
) -> Result<()> {
    // Group duplicate primitives first, then reduce in source order. Summing
    // their stored coefficients before division also preserves exact cancellation.
    let mut weights: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for (&exponent, &coefficient) in source.exponents.iter().zip(&source.coefficients) {
        if coefficient != 0.0 {
            weights
                .entry(indices[&key(source, exponent)])
                .or_default()
                .push(coefficient);
        }
    }
    for (index, coefficients) in weights {
        let shell = &primitive.shells[index];
        let factor = sum(&coefficients) / shell.coefficients[0];
        if !factor.is_finite() {
            return Err(invalid("primitive contraction weight overflow"));
        }
        if source.pure && !shell.pure && source.l > 1 {
            let transform = source.transform();
            for i in 0..shell.size() {
                for j in 0..source.size() {
                    out.set(
                        offsets[index] + i,
                        column + j,
                        factor * transform[i * source.size() + j],
                    );
                }
            }
        } else {
            for i in 0..source.size() {
                out.set(offsets[index] + i, column + i, factor);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
