//! The Hamiltonian applied to a vector over string pairs, without its
//! matrix.
//!
//! With `E_pq` the excitation of one spin, the Hamiltonian of
//! [`crate::casci`] is
//!
//! ```text
//! H = Σ_σ [ Σ_pq k_pq E^σ_pq + ½ Σ_pqrs (pq|rs) E^σ_pq E^σ_rs ]
//!     + Σ_pqrs (pq|rs) E^α_pq E^β_rs,        k_pq = h_pq − ½ Σ_r (pr|rq),
//! ```
//!
//! and its product with a vector `C[I_α, I_β]` falls into the three parts
//! of Olsen, Roos, Jørgensen and Jensen, J. Chem. Phys. 89, 2185 (1988),
//! built on the excitation-list resolution of Knowles and Handy, Chem. Phys.
//! Lett. 111, 315 (1984):
//!
//! * beta–beta: the bracket acts on the beta string alone, so it is a matrix
//!   over beta strings applied to every row of `C`;
//! * alpha–alpha: the same matrix over alpha strings, applied to every
//!   column;
//! * alpha–beta: for every single excitation of the alpha string and every
//!   single excitation of the beta string, one integral and one element of
//!   `C`.
//!
//! The same-spin matrices are held sparse ([`Csr`]): a string couples to the
//! strings one or two excitations away. The mixed part reads the integrals
//! as a tensor of its own, which is what lets the same routine apply `S²`
//! and a spin penalty: `S² = S_z(S_z + 1) + N_β − Σ_pq E^α_pq E^β_qp`.
//!
//! Every element of the product is accumulated by one task, in the order of
//! the lists, so the result does not depend on the number of threads.

use std::borrow::Cow;

use qemicore_common::{QError, Result, ctx::Ctx};
use rayon::prelude::*;

use super::strings::{Space, Strings};
use crate::active::ActiveHamiltonian;

/// A sparse square matrix by rows, columns ascending within a row.
#[derive(Debug)]
pub(super) struct Csr {
    starts: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl Csr {
    /// Row `index`: columns and values.
    fn row(&self, index: usize) -> (&[u32], &[f64]) {
        let range = self.starts[index]..self.starts[index + 1];
        (&self.columns[range.clone()], &self.values[range])
    }

    /// The diagonal element of row `index`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a row index is a string address, below the 32-bit sector ceiling"
    )]
    fn diagonal(&self, index: usize) -> f64 {
        let (columns, values) = self.row(index);
        columns
            .binary_search(&(index as u32))
            .map_or(0.0, |at| values[at])
    }

    /// Stored elements.
    #[cfg(test)]
    pub(super) fn stored(&self) -> usize {
        self.values.len()
    }
}

/// The same-spin part of the Hamiltonian over the strings of one spin: row
/// `I` holds `⟨J| Σ k E + ½ Σ (pq|rs) E E |I⟩` for every `J` it reaches.
fn same_spin(ctx: &Ctx, strings: &Strings, k: &[f64], g: &[f64]) -> Result<Csr> {
    let m = strings.orbitals;
    let m2 = m * m;
    let count = strings.len();
    let rows: Vec<(Vec<u32>, Vec<f64>)> = (0..count)
        .into_par_iter()
        .map_init(
            || (vec![0.0_f64; count], vec![false; count], Vec::<u32>::new()),
            |(dense, seen, touched), index| -> Result<(Vec<u32>, Vec<f64>)> {
                ctx.check_cancelled()?;
                let mut add = |target: u32, value: f64| {
                    let at = target as usize;
                    if !seen[at] {
                        seen[at] = true;
                        touched.push(target);
                    }
                    dense[at] += value;
                };
                let (first, operators, signs) = strings.excitations(index);
                for ((&middle, &operator), &sign) in first.iter().zip(operators).zip(signs) {
                    // The list holds q·m + p for E_pq; the integral wants
                    // p·m + q.
                    let rs = operator as usize % m * m + operator as usize / m;
                    add(middle, sign * k[rs]);
                    let (second, operators, signs) = strings.excitations(middle as usize);
                    for ((&last, &operator), &other) in second.iter().zip(operators).zip(signs) {
                        let pq = operator as usize % m * m + operator as usize / m;
                        add(last, 0.5 * sign * other * g[pq * m2 + rs]);
                    }
                }
                touched.sort_unstable();
                let mut columns = Vec::with_capacity(touched.len());
                let mut values = Vec::with_capacity(touched.len());
                for &target in touched.iter() {
                    let at = target as usize;
                    if dense[at] != 0.0 {
                        columns.push(target);
                        values.push(dense[at]);
                    }
                    dense[at] = 0.0;
                    seen[at] = false;
                }
                touched.clear();
                Ok((columns, values))
            },
        )
        .collect::<Result<_>>()?;
    let stored = rows.iter().map(|(columns, _)| columns.len()).sum();
    let mut starts = Vec::with_capacity(count + 1);
    let mut columns = Vec::with_capacity(stored);
    let mut values = Vec::with_capacity(stored);
    starts.push(0);
    for (row_columns, row_values) in rows {
        columns.extend_from_slice(&row_columns);
        values.extend_from_slice(&row_values);
        starts.push(columns.len());
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(QError::Numeric {
            operation: "casci/direct".into(),
            message: "nonfinite same-spin Hamiltonian element".into(),
        });
    }
    Ok(Csr {
        starts,
        columns,
        values,
    })
}

/// The same-spin matrices of one Hamiltonian in one sector.
#[derive(Debug)]
pub(super) struct Tables {
    alpha: Csr,
    /// `None` when the beta strings, and so the matrix, are the alpha ones.
    beta: Option<Csr>,
}

impl Tables {
    /// Build both matrices from the integrals of `h`.
    pub(super) fn new(ctx: &Ctx, space: &Space, h: &ActiveHamiltonian) -> Result<Self> {
        let m = space.orbitals;
        let g = &h.two_body;
        let mut k = vec![0.0; m * m];
        for p in 0..m {
            for q in 0..m {
                let mut value = h.one_body.get(p, q);
                for r in 0..m {
                    value -= 0.5 * g[((p * m + r) * m + r) * m + q];
                }
                k[p * m + q] = value;
            }
        }
        let alpha = same_spin(ctx, space.alpha(), &k, g)?;
        let beta = if space.shared() {
            None
        } else {
            Some(same_spin(ctx, space.beta(), &k, g)?)
        };
        Ok(Self { alpha, beta })
    }

    fn beta(&self) -> &Csr {
        self.beta.as_ref().unwrap_or(&self.alpha)
    }

    /// Stored elements of both matrices.
    #[cfg(test)]
    pub(super) fn stored(&self) -> usize {
        self.alpha.stored() + self.beta.as_ref().map_or(0, Csr::stored)
    }
}

/// A spin-free operator of the form of the Hamiltonian, ready to apply.
#[derive(Debug)]
pub(super) struct Operator<'a> {
    space: &'a Space,
    /// The same-spin matrices; `None` for an operator without that part.
    tables: Option<&'a Tables>,
    /// Coefficient of `E^α_pq E^β_rs`, flat `m⁴` at `(p·m + q)·m² + r·m + s`.
    mixed: Cow<'a, [f64]>,
    /// Multiple of the identity.
    constant: f64,
}

impl<'a> Operator<'a> {
    /// `H + penalty · (S² − S(S + 1))` for the Hamiltonian `h`, `S` the
    /// spin the sector is high-spin for; `penalty = 0` is `H` itself.
    pub(super) fn hamiltonian(
        space: &'a Space,
        tables: &'a Tables,
        h: &ActiveHamiltonian,
        penalty: f64,
    ) -> Self {
        let m = space.orbitals;
        let mut mixed = h.two_body.clone();
        let mut constant = 0.0;
        if penalty != 0.0 {
            for p in 0..m {
                for q in 0..m {
                    mixed[(p * m + q) * m * m + q * m + p] -= penalty;
                }
            }
            let (alpha, beta) = (space.sector.alpha as f64, space.sector.beta as f64);
            let projection = 0.5 * (alpha - beta);
            let spin = projection.abs();
            constant = penalty * (projection * (projection + 1.0) + beta - spin * (spin + 1.0));
        }
        Self {
            space,
            tables: Some(tables),
            mixed: Cow::Owned(mixed),
            constant,
        }
    }

    /// The Hamiltonian whose same-spin matrices are `tables` and whose
    /// mixed-spin integrals are `mixed`, borrowed: what
    /// [`Self::hamiltonian`] builds without a penalty, without the copy.
    pub(super) fn borrowed(space: &'a Space, tables: &'a Tables, mixed: &'a [f64]) -> Self {
        Self {
            space,
            tables: Some(tables),
            mixed: Cow::Borrowed(mixed),
            constant: 0.0,
        }
    }

    /// `S²`.
    pub(super) fn spin_squared(space: &'a Space) -> Self {
        let m = space.orbitals;
        let mut mixed = vec![0.0; m * m * m * m];
        for p in 0..m {
            for q in 0..m {
                mixed[(p * m + q) * m * m + q * m + p] = -1.0;
            }
        }
        let (alpha, beta) = (space.sector.alpha as f64, space.sector.beta as f64);
        let projection = 0.5 * (alpha - beta);
        Self {
            space,
            tables: None,
            mixed: Cow::Owned(mixed),
            constant: projection * (projection + 1.0) + beta,
        }
    }

    /// The diagonal of the operator, in the string-pair layout.
    pub(super) fn diagonal(&self) -> Vec<f64> {
        let m = self.space.orbitals;
        let (alpha, beta) = (self.space.alpha(), self.space.beta());
        let nb = beta.len();
        let occupied = |mask: u32| (0..m).filter(move |p| mask & (1 << p) != 0);
        let same_beta: Vec<f64> = (0..nb)
            .map(|ib| self.tables.map_or(0.0, |tables| tables.beta().diagonal(ib)))
            .collect();
        let mut out = Vec::with_capacity(alpha.len() * nb);
        for (ia, &a) in alpha.masks.iter().enumerate() {
            let same_alpha = self.tables.map_or(0.0, |tables| tables.alpha.diagonal(ia));
            for (ib, &b) in beta.masks.iter().enumerate() {
                let mut value = self.constant + same_alpha + same_beta[ib];
                for p in occupied(a) {
                    for r in occupied(b) {
                        value += self.mixed[(p * m + p) * m * m + r * m + r];
                    }
                }
                out.push(value);
            }
        }
        out
    }

    /// `out = O c`, both in the string-pair layout.
    ///
    /// # Errors
    /// Cancellation.
    pub(super) fn apply(&self, ctx: &Ctx, c: &[f64], out: &mut [f64]) -> Result<()> {
        let m2 = self.space.orbitals * self.space.orbitals;
        let (alpha, beta) = (self.space.alpha(), self.space.beta());
        let nb = beta.len();
        out.par_chunks_mut(nb)
            .enumerate()
            .try_for_each(|(ia, row)| -> Result<()> {
                ctx.check_cancelled()?;
                let own = &c[ia * nb..][..nb];
                for (value, &x) in row.iter_mut().zip(own) {
                    *value = self.constant * x;
                }
                if let Some(tables) = self.tables {
                    // Beta–beta: the beta matrix on this row.
                    let matrix = tables.beta();
                    for (ib, value) in row.iter_mut().enumerate() {
                        let (columns, values) = matrix.row(ib);
                        let mut acc = 0.0;
                        for (&column, &element) in columns.iter().zip(values) {
                            acc += element * own[column as usize];
                        }
                        *value += acc;
                    }
                    // Alpha–alpha: rows of the vector, weighted by this row
                    // of the alpha matrix.
                    let (columns, values) = tables.alpha.row(ia);
                    for (&column, &element) in columns.iter().zip(values) {
                        let other = &c[column as usize * nb..][..nb];
                        for (value, &x) in row.iter_mut().zip(other) {
                            *value += element * x;
                        }
                    }
                }
                // Alpha–beta.
                let (targets, operators, signs) = alpha.excitations(ia);
                for ((&ja, &operator), &sign) in targets.iter().zip(operators).zip(signs) {
                    let integrals = &self.mixed[operator as usize * m2..][..m2];
                    let other = &c[ja as usize * nb..][..nb];
                    for (ib, value) in row.iter_mut().enumerate() {
                        let (targets, operators, signs) = beta.excitations(ib);
                        let mut acc = 0.0;
                        for ((&jb, &operator), &s) in targets.iter().zip(operators).zip(signs) {
                            acc += s * integrals[operator as usize] * other[jb as usize];
                        }
                        *value += sign * acc;
                    }
                }
                Ok(())
            })
    }
}
