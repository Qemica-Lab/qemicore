//! A template's internally contracted functions in the basis that makes the
//! label-preserving part of the zeroth-order operator diagonal.
//!
//! The functions are those of `mrpt/contracted.rs`, built and
//! orthonormalised by its procedure — discard under
//! [`NORM_THRESHOLD`], normalise, diagonalise the overlap and discard
//! directions under the caller's threshold, repeat once symmetrically — so
//! the span kept is the frame's. Two things are added to what the partially
//! contracted NEVPT2 keeps of the same functions:
//!
//! - the operator diagonalised in the span is the active part of the
//!   generalised Fock operator, `Σ_tu f_tu E_tu − ⟨0|Σ_tu f_tu E_tu|0⟩`,
//!   applied determinant by determinant in each block's sector;
//! - with an IPEA shift, its matrix among the functions (`mrpt/ipea.rs`)
//!   is added to that operator before it is diagonalised, so the shift is
//!   part of the diagonal denominators and of the eigenfunctions;
//! - every kept function is also held as its **expansion** in the functions
//!   as listed, `Y_k = Σ_ν e_kν Ω_ν` with `Ω_ν = E_pq E_rs|0⟩`, because the
//!   coupling between label sets is evaluated by applying one more
//!   excitation operator to each `Ω_ν` as an operator string
//!   (`caspt2/coupling.rs`), where no sign convention between blocks of
//!   different label sets has to be chosen.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, linalg};
use rayon::prelude::*;

use super::super::algebra::{Active, Space};
use super::super::classes::{self, Template};
use crate::casci::ladder;
use crate::mrpt::NORM_THRESHOLD;
use crate::mrpt::frame::{SectorTable, dot, internal, occupied};
use crate::mrpt::ipea::{self, Canonical};

/// `out += Σ_tu f_tu E_tu x` over one sector's determinants, with `fock`
/// the active block of the generalised Fock matrix.
pub(super) fn apply_fock(
    table: &SectorTable,
    fock: &Matrix<f64>,
    x: &[f64],
    out: &mut [f64],
) -> Result<()> {
    let m = fock.rows();
    for (&determinant, &amplitude) in table.determinants.iter().zip(x) {
        if amplitude == 0.0 {
            continue;
        }
        for bit in occupied(determinant) {
            let (from, spin) = (bit / 2, bit % 2);
            let Some((without, first)) = ladder(determinant, bit, false) else {
                continue;
            };
            for to in 0..m {
                let element = fock.get(to, from);
                if element == 0.0 {
                    continue;
                }
                if let Some((target, second)) = ladder(without, 2 * to + spin, true) {
                    let at = table
                        .position(target)
                        .ok_or_else(|| internal("the active Fock operator left its sector"))?;
                    out[at] += first * second * element * amplitude;
                }
            }
        }
    }
    Ok(())
}

/// The kept functions of one template.
#[derive(Debug)]
pub(super) struct Contracted {
    /// Functions listed for a group before any was discarded.
    pub(super) generated: usize,
    /// Functions kept: the template's share of the equations per group.
    pub(super) kept: usize,
    /// Eigenvalues of `Σ_tu f_tu E_tu − ⟨0|Σ_tu f_tu E_tu|0⟩`, plus the IPEA
    /// shift when there is one, in the kept span: a group's diagonal
    /// denominators less the orbital energies of its labels.
    pub(super) values: Vec<f64>,
    /// The eigenfunctions over a group's vector, `kept × length`, one per
    /// row.
    pub(super) vectors: Vec<f64>,
    /// Positions, in the list of `classes::products`, of the functions that
    /// passed the norm threshold.
    pub(super) sources: Vec<usize>,
    /// `e_kν`: each eigenfunction over those listed functions as built, not
    /// normalised; `kept × sources.len()`, one eigenfunction per row.
    pub(super) expansion: Vec<f64>,
}

/// `matrix^{-1/2}` applied to rows, as `contracted::contract`, returning
/// with each new row its coefficients over the old ones.
fn orthonormalise(
    ctx: &Ctx,
    rows: &[Vec<f64>],
    length: usize,
    threshold: f64,
    symmetric: bool,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let count = rows.len();
    if count == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut overlap = Matrix::square(count);
    for i in 0..count {
        ctx.check_cancelled()?;
        for j in 0..=i {
            let value = dot(&rows[i], &rows[j]);
            overlap.set(i, j, value);
            overlap.set(j, i, value);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &overlap)?;
    let kept: Vec<usize> = (0..count).filter(|&k| values[k] > threshold).collect();
    let mut coefficients: Vec<Vec<f64>> = kept
        .iter()
        .map(|&k| {
            let scale = values[k].sqrt().recip();
            (0..count).map(|j| vectors.get(j, k) * scale).collect()
        })
        .collect();
    if symmetric {
        coefficients = (0..count)
            .map(|j| {
                let mut row = vec![0.0; count];
                for (&k, canonical) in kept.iter().zip(&coefficients) {
                    let factor = vectors.get(j, k);
                    for (value, &c) in row.iter_mut().zip(canonical) {
                        *value += factor * c;
                    }
                }
                row
            })
            .collect();
    }
    let combined = coefficients
        .iter()
        .map(|row| combine(row, rows, length))
        .collect();
    Ok((combined, coefficients))
}

/// `Σ_j factors_j rows_j`.
fn combine(factors: &[f64], rows: &[Vec<f64>], length: usize) -> Vec<f64> {
    let mut out = vec![0.0; length];
    for (&factor, row) in factors.iter().zip(rows) {
        if factor != 0.0 {
            for (value, &x) in out.iter_mut().zip(row) {
                *value += factor * x;
            }
        }
    }
    out
}

impl Contracted {
    /// Build, orthonormalise and diagonalise a template's functions.
    ///
    /// `fock` is the active block of the generalised Fock matrix and
    /// `expectation` its expectation value in the reference; `canonical`
    /// asks for the IPEA shift.
    ///
    /// # Errors
    /// Cancellation, eigensolver failures, and an internal error when a
    /// function leaves its group or its primitives.
    #[allow(
        clippy::too_many_lines,
        reason = "one procedure from the listed functions to their eigenfunctions, in order"
    )]
    pub(super) fn build(
        ctx: &Ctx,
        active: &Active,
        spaces: &[Space],
        template: &Template,
        fock: &Matrix<f64>,
        expectation: f64,
        threshold: f64,
        canonical: Option<&Canonical>,
    ) -> Result<Self> {
        let empty = active.sector.alpha + active.sector.beta == 0;
        let list = classes::products(template, active.orbitals, empty);
        let length = template.length;
        let mut raw = Vec::new();
        let mut sources = Vec::new();
        let mut scales = Vec::new();
        for (at, product) in list.iter().enumerate() {
            ctx.check_cancelled()?;
            let mut vector = classes::function(active, spaces, template, product)?;
            let norm_squared = dot(&vector, &vector);
            if norm_squared > NORM_THRESHOLD {
                let scale = norm_squared.sqrt().recip();
                for x in &mut vector {
                    *x *= scale;
                }
                raw.push(vector);
                sources.push(at);
                scales.push(scale);
            }
        }
        let (first, onto_raw) = orthonormalise(ctx, &raw, length, threshold, false)?;
        drop(raw);
        let (basis, onto_first) = orthonormalise(ctx, &first, length, 0.5, true)?;
        drop(first);
        let kept = basis.len();
        if kept == 0 {
            return Ok(Self {
                generated: list.len(),
                kept,
                values: Vec::new(),
                vectors: Vec::new(),
                sources,
                expansion: Vec::new(),
            });
        }

        // `(F_act − ⟨F_act⟩) x` for every basis function, block by block in
        // the determinants of the block's sector; one function per worker,
        // each image a serial sum.
        let images: Vec<Vec<f64>> = basis
            .par_iter()
            .map(|x| -> Result<Vec<f64>> {
                ctx.check_cancelled()?;
                let mut image = vec![0.0; length];
                for block in &template.blocks {
                    let space = &spaces[block.space];
                    let table = &active.sectors[space.sector];
                    let range = block.offset..block.offset + space.rank;
                    let mut expanded = vec![0.0; table.dimension()];
                    let mut applied = vec![0.0; table.dimension()];
                    space.expand(&x[range.clone()], &mut expanded);
                    apply_fock(table, fock, &expanded, &mut applied)?;
                    space.project(&applied, 1.0, &mut image[range.clone()]);
                    for (value, &component) in image[range.clone()].iter_mut().zip(&x[range]) {
                        *value -= expectation * component;
                    }
                }
                Ok(image)
            })
            .collect::<Result<_>>()?;
        let mut matrix = Matrix::square(kept);
        for (k, image) in images.iter().enumerate() {
            for (j, bra) in basis.iter().enumerate() {
                matrix.set(j, k, dot(bra, image));
            }
        }
        drop(images);
        for j in 0..kept {
            for k in 0..j {
                let mean = 0.5 * (matrix.get(j, k) + matrix.get(k, j));
                matrix.set(j, k, mean);
                matrix.set(k, j, mean);
            }
        }
        let generators = canonical.and_then(|canonical| {
            ipea::generators(
                canonical,
                template.class,
                template.paired_holes,
                template.paired_particles,
                empty,
            )
        });
        if let Some(generators) = &generators {
            // The shift is defined on every listed function as built.
            let functions = list
                .iter()
                .map(|product| classes::function(active, spaces, template, product))
                .collect::<Result<Vec<_>>>()?;
            let orthonormal: Vec<&[f64]> = basis.iter().map(Vec::as_slice).collect();
            let shift = ipea::matrix(ctx, generators, &functions, &orthonormal, threshold)?;
            for j in 0..kept {
                for k in 0..kept {
                    matrix.set(j, k, matrix.get(j, k) + shift.get(j, k));
                }
            }
        }
        let (values, rotation) = linalg::eigh(ctx, &matrix)?;

        let listed = sources.len();
        let mut vectors = vec![0.0; kept * length];
        let mut expansion = vec![0.0; kept * listed];
        for k in 0..kept {
            ctx.check_cancelled()?;
            let row = &mut vectors[k * length..(k + 1) * length];
            // Over the first orthonormalisation's functions, then over the
            // normalised listed ones, then with their norms removed.
            let mut over_first = vec![0.0; onto_first.first().map_or(0, Vec::len)];
            for (j, x) in basis.iter().enumerate() {
                let factor = rotation.get(j, k);
                if factor != 0.0 {
                    for (value, &component) in row.iter_mut().zip(x) {
                        *value += factor * component;
                    }
                    for (value, &c) in over_first.iter_mut().zip(&onto_first[j]) {
                        *value += factor * c;
                    }
                }
            }
            let target = &mut expansion[k * listed..(k + 1) * listed];
            for (&factor, coefficients) in over_first.iter().zip(&onto_raw) {
                if factor != 0.0 {
                    for (value, &c) in target.iter_mut().zip(coefficients) {
                        *value += factor * c;
                    }
                }
            }
            for (value, &scale) in target.iter_mut().zip(&scales) {
                *value *= scale;
            }
        }
        Ok(Self {
            generated: list.len(),
            kept,
            values,
            vectors,
            sources,
            expansion,
        })
    }

    /// The `k`-th eigenfunction over a group's vector.
    pub(super) fn vector(&self, k: usize) -> &[f64] {
        let length = self.vectors.len() / self.kept;
        &self.vectors[k * length..(k + 1) * length]
    }
}
