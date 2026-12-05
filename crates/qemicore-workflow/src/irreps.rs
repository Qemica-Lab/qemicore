//! Orbital symmetry labels: which irreducible representation of the
//! molecule's abelian point group each orbital carries (the first use of
//! the symmetry the detector finds).
//!
//! # The character of an orbital, by quadrature
//!
//! Every group the detector reports characters for is abelian, so every
//! irrep is one-dimensional and an orbital that respects the symmetry is
//! carried into `±` itself by each operation `R`: `ψ(R⁻¹r) = χ(R) ψ(r)` with
//! `χ(R) = ±1`. Measuring `χ(R)` therefore needs the overlap of the orbital
//! with its own image,
//!
//! ```text
//! χ_i(R) = ⟨ψ_i | ψ_i ∘ R⁻¹⟩ / ⟨ψ_i | ψ_i⟩,
//! ```
//!
//! and the image of a basis function under a lab-frame operation is the
//! trap: the sign arithmetic is elementary only when the
//! symmetry frame is axis-aligned with the input, and needs a real
//! solid-harmonic rotation otherwise. The overlap does not care. It is an
//! integral, and on the molecular grid it is a quadrature over the basis
//! evaluated at `r` and at `R⁻¹r`: `M(R)_μν = Σ_p w_p φ_μ(r_p) φ_ν(R⁻¹ r_p)`,
//! then `χ_i(R) = c_iᵀ M(R) c_i / c_iᵀ M(E) c_i`. No angular transformation
//! is written anywhere, so no frame can be wrong. The cost is one
//! basis-value table per operation, which is what a DFT job pays per
//! Fock build.
//!
//! The grid is the same Becke grid the density-functional code integrates
//! on, and the quadrature error shows up as a character that is not quite
//! `±1`. An orbital whose characters are all within [`TOLERANCE`] of `±1`
//! is labelled by the irrep those signs name; one that is not — a pair of
//! near-degenerate orbitals the SCF mixed, or a symmetry the geometry has
//! only approximately — is labelled `?`, and the largest deviation seen is
//! reported so a reader can tell noise from mixing.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_dft::basis_eval;
use qemicore_dft::grid::{GridSettings, MolecularGrid};
use qemicore_mol::symmetry::Symmetry;
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::dense::Matrix;

pub(crate) mod ordinary;
/// Complete native admission and independently retained label output.
pub mod owned;

/// Points evaluated per basis-function table, bounding the table's size.
const CHUNK: usize = 8192;

/// How far a character may sit from `±1` and still be read as that sign.
///
/// Grid quadrature on the default grid leaves characters within about
/// `1e-4` of `±1` for a symmetric orbital; a mixed orbital sits anywhere in
/// between. A tenth is far above the first and far below a genuine mixture.
pub const TOLERANCE: f64 = 0.1;

/// The labels of one orbital set.
#[derive(Debug, Clone, PartialEq)]
pub struct Labels {
    /// One irrep label per orbital, in the coefficient matrix's column order;
    /// `?` for an orbital whose characters name no irrep.
    pub labels: Vec<String>,
    /// The largest `| |χ| − 1 |` over every orbital and operation: the
    /// quadrature's noise for a symmetric set, the mixing for one that is
    /// not.
    pub deviation: f64,
}

/// Label the columns of `coefficients` by the irreps of `symmetry.abelian`.
///
/// # Errors
/// Passes through a grid or basis table over the memory budget, and
/// cancellation; returns [`QError::Numeric`] if an orbital has no norm.
pub fn label(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    coefficients: &Matrix<f64>,
    symmetry: &Symmetry,
    settings: GridSettings,
) -> Result<Labels> {
    owned::validate(ctx, mol, basis, coefficients, symmetry, settings)?;
    let ctx = ctx.child("irreps");
    let nbf = basis.n_functions();
    let nmo = coefficients.cols();
    if let ([_identity], [only]) = (symmetry.operations.as_slice(), symmetry.irreps()) {
        // The trivial group: the identity's character is the norm, every
        // orbital is totally symmetric and nothing deviates. The quadrature
        // would say the same of each orbital, bit for bit, and is not run.
        return Ok(Labels {
            labels: vec![only.label.to_owned(); nmo],
            deviation: 0.0,
        });
    }
    let grid = MolecularGrid::build(&ctx, mol, settings)?;
    let irreps = symmetry.irreps();

    // The overlap matrices M(R), one per operation, in the operation order
    // the character table is written in. The identity is among them and is
    // the normalization.
    let mut overlaps: Vec<Matrix<f64>> = Vec::with_capacity(symmetry.operations.len());
    for operation in &symmetry.operations {
        ctx.check_cancelled()?;
        let origin = [symmetry.origin.x, symmetry.origin.y, symmetry.origin.z];
        // R⁻¹ = Rᵀ for an orthogonal operation, applied about the group's
        // origin as `Symmetry::apply` applies R.
        let images: Vec<Point> = grid
            .points
            .iter()
            .map(|p| {
                let rel = [p.x - origin[0], p.y - origin[1], p.z - origin[2]];
                let m = operation.matrix;
                let out = [
                    m[0][0] * rel[0] + m[1][0] * rel[1] + m[2][0] * rel[2],
                    m[0][1] * rel[0] + m[1][1] * rel[1] + m[2][1] * rel[2],
                    m[0][2] * rel[0] + m[1][2] * rel[1] + m[2][2] * rel[2],
                ];
                Point::bohr(out[0] + origin[0], out[1] + origin[1], out[2] + origin[2])
            })
            .collect();
        overlaps.push(overlap(
            &ctx,
            basis,
            &grid.points,
            &images,
            &grid.weights,
            nbf,
        )?);
    }

    let mut labels = Vec::with_capacity(nmo);
    let mut deviation = 0.0_f64;
    for i in 0..nmo {
        ctx.check_cancelled()?;
        let column = coefficients.column(i);
        let characters: Vec<f64> = overlaps.iter().map(|m| quadratic(m, column)).collect();
        let norm = characters[0];
        if !(norm.is_finite() && norm > 0.0) {
            return Err(QError::Numeric {
                operation: "irreps".into(),
                message: format!("orbital {i} has norm {norm} on the grid"),
            });
        }
        let mut signs: Vec<Option<i8>> = Vec::with_capacity(characters.len());
        for chi in &characters {
            let normalized = chi / norm;
            if !normalized.is_finite() {
                return Err(QError::Numeric {
                    operation: "irreps".into(),
                    message: "nonfinite orbital symmetry character".into(),
                });
            }
            deviation = deviation.max((normalized.abs() - 1.0).abs());
            signs.push(if (normalized - 1.0).abs() <= TOLERANCE {
                Some(1)
            } else if (normalized + 1.0).abs() <= TOLERANCE {
                Some(-1)
            } else {
                None
            });
        }
        let found = if signs.iter().all(Option::is_some) {
            irreps
                .iter()
                .find(|irrep| {
                    irrep
                        .characters
                        .iter()
                        .zip(&signs)
                        .all(|(c, s)| Some(*c) == *s)
                })
                .map(|irrep| irrep.label.to_owned())
        } else {
            None
        };
        labels.push(found.unwrap_or_else(|| "?".to_owned()));
    }
    ctx.check_cancelled()?;
    Ok(Labels { labels, deviation })
}

/// `M_μν = Σ_p w_p φ_μ(r_p) φ_ν(r′_p)`, the two point sets evaluated in
/// matching chunks and each chunk contracted as one matrix product,
/// `(wΦ)·Φ′ᵀ` with a point to a column, which the pool shares out.
fn overlap(
    ctx: &Ctx,
    basis: &BasisSet,
    points: &[Point],
    images: &[Point],
    weights: &[f64],
    nbf: usize,
) -> Result<Matrix<f64>> {
    let mut m = Matrix::zeros(nbf, nbf);
    for ((chunk, image_chunk), weight_chunk) in points
        .chunks(CHUNK)
        .zip(images.chunks(CHUNK))
        .zip(weights.chunks(CHUNK))
    {
        ctx.check_cancelled()?;
        let here = basis_eval::evaluate(ctx, basis, chunk, false)?;
        let there = basis_eval::evaluate(ctx, basis, image_chunk, false)?;
        let count = weight_chunk.len();
        let mut weighted = Vec::with_capacity(nbf * count);
        let mut imaged = Vec::with_capacity(nbf * count);
        for (p, w) in weight_chunk.iter().enumerate() {
            weighted.extend(here.row(p).iter().take(nbf).map(|value| w * value));
            imaged.extend(there.row(p).iter().take(nbf).copied());
        }
        let weighted = Matrix::from_col_major(nbf, count, weighted)?;
        let imaged = Matrix::from_col_major(nbf, count, imaged)?;
        m = m.axpy(1.0, &weighted.matmul(&imaged.transpose())?)?;
    }
    Ok(m)
}

/// `cᵀ M c`.
fn quadratic(m: &Matrix<f64>, c: &[f64]) -> f64 {
    let mut total = 0.0;
    for (mu, c_mu) in c.iter().enumerate() {
        if *c_mu == 0.0 {
            continue;
        }
        let row: f64 = c
            .iter()
            .enumerate()
            .map(|(nu, c_nu)| m.get(mu, nu) * c_nu)
            .sum();
        total += c_mu * row;
    }
    total
}
