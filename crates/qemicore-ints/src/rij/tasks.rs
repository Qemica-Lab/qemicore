//! The density-fitted build taken apart along the auxiliary index, for a
//! caller that runs the pieces somewhere else and folds them itself.
//!
//! Every contraction of [`crate::rij`] ends in a running sum over the
//! auxiliary index `P`, ascending, whose `P`-th term reads the `P`-th slab of
//! the fitted tensor and nothing of any other slab:
//!
//! ```text
//! J_μν  += B^P_μν γ_P,                    γ_P  = Σ_λσ B^P_λσ D_λσ
//! K_μν  += Σ_k s_k X^P_μk X^P_νk           X^P  = B^P L          (μ ≥ ν, mirrored)
//! K_μν  += Σ_σ T^P_μσ B^P_νσ               T^P  = B^P D          (general)
//! ```
//!
//! [`aux_partials`] returns that term for each `P` of a range — the
//! in-process expressions, in the in-process order — as a
//! [`Partial`], the accumulator type of the
//! direct build's split. Folded into [`Partial::zeros`] in `P` order, the
//! terms are the in-process running sum **bit for bit**: the fold adds each
//! term to the same accumulator in the same order, and a term that reaches
//! the fold as `0.0 + t` instead of `t` differs only when `t` is `−0.0`,
//! which leaves any accumulator that started at `+0.0` unchanged either way.
//! Folding runs of `P` first (tiles) and then the tiles changes the
//! association and so the last bits, but nothing else.
//!
//! The symmetric exchange needs the density's signed factor `L`, `s`, which
//! the in-process build computes once per density from its
//! eigendecomposition or from the occupied orbitals; [`Factor`] is that
//! computation, the in-process one, handed out so that it is done once and
//! travels with the density.
//!
//! # What is not here
//!
//! The fit itself is not split: [`crate::df::fit`] inverts the whole metric,
//! and every holder of a tile needs the whole tensor, so a caller that tiles
//! the build divides the arithmetic, not the storage.

use std::ops::Range;

use rayon::prelude::*;

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::{orbital_factor, require_shape, require_tensor, row_major, symmetric_factor};
use crate::df::Fitted;
use crate::direct::tasks::{Partial, Parts};

/// The signed factor of a symmetric density, `D = Σ_k s_k L_k L_kᵀ`, as the
/// symmetric exchange build uses it.
#[derive(Debug, Clone, PartialEq)]
pub struct Factor {
    /// Number of directions `m`.
    pub columns: usize,
    /// `L`, row-major `nbf × m`.
    pub values: Vec<f64>,
    /// `s_k`, one per direction.
    pub signs: Vec<f64>,
}

impl Factor {
    /// The factor [`super::exchange_symmetric`] computes from a density's
    /// eigendecomposition.
    ///
    /// # Errors
    /// [`QError::Numeric`] for a density that does not match the tensor;
    /// the eigensolver's failures and cancellation.
    pub fn of_density(ctx: &Ctx, density: &Matrix<f64>, fitted: &Fitted) -> Result<Self> {
        require_shape(fitted, density, "rij::tasks::Factor::of_density")?;
        ctx.check_cancelled()?;
        let (values, signs) = symmetric_factor(ctx, density)?;
        Ok(Self {
            columns: signs.len(),
            values,
            signs,
        })
    }

    /// The factor [`super::exchange_from_orbitals`] takes from the occupied
    /// orbitals of `scale · C_occ C_occᵀ`.
    ///
    /// # Errors
    /// [`QError::Numeric`] when the coefficients do not match the tensor.
    pub fn of_orbitals(
        coefficients: &Matrix<f64>,
        occupied: usize,
        scale: f64,
        fitted: &Fitted,
    ) -> Result<Self> {
        require_tensor(fitted, "rij::tasks::Factor::of_orbitals")?;
        if coefficients.rows() != fitted.nbf || occupied > coefficients.cols() {
            return Err(QError::Numeric {
                operation: "rij::tasks::Factor::of_orbitals".into(),
                message: format!(
                    "{occupied} occupied of {}×{} coefficients against {} fitted basis functions",
                    coefficients.rows(),
                    coefficients.cols(),
                    fitted.nbf
                ),
            });
        }
        let (values, signs) = orbital_factor(coefficients, occupied, scale);
        Ok(Self {
            columns: occupied,
            values,
            signs,
        })
    }

    /// A factor from its parts, checked against `nbf`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the lengths do not agree.
    pub fn from_parts(nbf: usize, values: Vec<f64>, signs: Vec<f64>) -> Result<Self> {
        let columns = signs.len();
        if values.len() != nbf * columns {
            return Err(QError::InvalidInput {
                field: "rij.factor".into(),
                message: format!(
                    "{} factor values for {nbf} functions and {columns} directions",
                    values.len()
                ),
            });
        }
        Ok(Self {
            columns,
            values,
            signs,
        })
    }
}

/// How the exchange of a pass is formed.
#[derive(Debug, Clone, Copy)]
pub enum Exchange<'a> {
    /// From the signed factor of each (symmetric) density, one per density:
    /// [`super::exchange_symmetric`] and [`super::exchange_from_orbitals`].
    /// Only the lower triangle is accumulated; [`into_matrices`] mirrors it.
    Factors(&'a [Factor]),
    /// From the density itself, no symmetry assumed:
    /// [`super::exchange_general`].
    General,
}

/// A digest of the fitted tensor by bits (FNV-1a over the dimensions and
/// every element): two tensors that agree here contract to the same bits.
#[must_use]
pub fn fingerprint(fitted: &Fitted) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |word: u64| {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    };
    eat(fitted.nbf as u64);
    eat(fitted.naux as u64);
    for value in &fitted.b {
        eat(value.to_bits());
    }
    hash
}

/// The terms of auxiliary functions `aux` of one pass, one [`Partial`] per
/// function in `P` order: `J` of every density when `parts.coulomb`, `K` of
/// every density by `exchange` when `parts.exchange`. Each is the in-process
/// build's `P`-th term, bit for bit, whatever the range and thread count.
///
/// # Errors
/// [`QError::InvalidInput`] for a range past the retained auxiliary functions
/// or a factor count that is not the density count; [`QError::Numeric`] for
/// a malformed tensor or a density or factor of the wrong shape; memory
/// admission for the range's terms; cancellation.
pub fn aux_partials(
    ctx: &Ctx,
    fitted: &Fitted,
    densities: &[&Matrix<f64>],
    parts: Parts,
    exchange: Exchange<'_>,
    aux: Range<usize>,
) -> Result<Vec<Partial>> {
    require_tensor(fitted, "rij::tasks::aux_partials")?;
    for density in densities {
        require_shape(fitted, density, "rij::tasks::aux_partials")?;
    }
    if aux.start > aux.end || aux.end > fitted.naux {
        return Err(QError::InvalidInput {
            field: "rij.tasks".into(),
            message: format!(
                "auxiliary range {}..{} is outside the {} retained functions",
                aux.start, aux.end, fitted.naux
            ),
        });
    }
    let n = fitted.nbf;
    if let Exchange::Factors(factors) = exchange
        && parts.exchange
    {
        if factors.len() != densities.len() {
            return Err(QError::InvalidInput {
                field: "rij.tasks".into(),
                message: format!(
                    "{} factors for {} densities",
                    factors.len(),
                    densities.len()
                ),
            });
        }
        for factor in factors {
            if factor.values.len() != n * factor.columns || factor.signs.len() != factor.columns {
                return Err(QError::Numeric {
                    operation: "rij::tasks::aux_partials".into(),
                    message: format!(
                        "a factor of {} values and {} signs for {n} functions and {} directions",
                        factor.values.len(),
                        factor.signs.len(),
                        factor.columns
                    ),
                });
            }
        }
    }
    ctx.check_cancelled()?;
    let slots = usize::from(parts.coulomb) + usize::from(parts.exchange);
    let bytes = (aux.len() * densities.len() * slots * n * n * size_of::<f64>()) as u64;
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    let flat: Vec<Vec<f64>> = densities.iter().map(|&d| row_major(d)).collect();
    aux.into_par_iter()
        .map(|q| {
            ctx.check_cancelled()?;
            let block = &fitted.b[q * n * n..(q + 1) * n * n];
            let mut values = Vec::with_capacity(densities.len() * slots * n * n);
            for (d, p) in flat.iter().enumerate() {
                if parts.coulomb {
                    values.extend(coulomb_term(block, p));
                }
                if parts.exchange {
                    values.extend(match exchange {
                        Exchange::Factors(factors) => factor_term(block, n, &factors[d]),
                        Exchange::General => general_term(block, n, p),
                    });
                }
            }
            Partial::from_values(n, densities.len(), parts, &values)
        })
        .collect()
}

/// The matrices of a folded pass, as the in-process builders return them:
/// the factor path's exchange mirrored from its lower triangle.
#[must_use]
pub fn into_matrices(total: Partial, exchange: Exchange<'_>) -> Vec<(Matrix<f64>, Matrix<f64>)> {
    let mirror = matches!(exchange, Exchange::Factors(_)) && total.parts().exchange;
    total
        .into_matrices()
        .into_iter()
        .map(|(j, k)| {
            if !mirror {
                return (j, k);
            }
            let n = k.rows();
            let mut full = Matrix::zeros(n, n);
            for mu in 0..n {
                for nu in 0..=mu {
                    let value = k.get(mu, nu);
                    full.set(mu, nu, value);
                    full.set(nu, mu, value);
                }
            }
            (j, full)
        })
        .collect()
}

/// `B^P_μν γ_P` with `γ_P = Σ_λσ B^P_λσ D_λσ`, as [`super::coulomb`] forms
/// and adds it.
fn coulomb_term(block: &[f64], density: &[f64]) -> Vec<f64> {
    let gamma = block.iter().zip(density).map(|(b, d)| b * d).sum::<f64>();
    let mut term = vec![0.0; block.len()];
    for (acc, b) in term.iter_mut().zip(block) {
        *acc += b * gamma;
    }
    term
}

/// `Σ_k s_k X^P_μk X^P_νk` on the lower triangle, `X^P = B^P L`, as the
/// symmetric exchange forms and adds it; the upper triangle is zero.
fn factor_term(block: &[f64], n: usize, factor: &Factor) -> Vec<f64> {
    let m = factor.columns;
    let mut term = vec![0.0; n * n];
    if m == 0 {
        return term;
    }
    // The in-process chains, link for link: `X^P_μk` fused over `ν`, the
    // term fused over `k` with the sign on the left factor.
    let mut xp = vec![0.0_f64; n * m];
    for mu in 0..n {
        let out = &mut xp[mu * m..(mu + 1) * m];
        for nu in 0..n {
            let b = block[mu * n + nu];
            for (acc, l) in out.iter_mut().zip(&factor.values[nu * m..(nu + 1) * m]) {
                *acc = b.mul_add(*l, *acc);
            }
        }
    }
    for mu in 0..n {
        let a = &xp[mu * m..(mu + 1) * m];
        for nu in 0..=mu {
            let b = &xp[nu * m..(nu + 1) * m];
            let mut sum = 0.0_f64;
            for k in 0..m {
                sum = (factor.signs[k] * a[k]).mul_add(b[k], sum);
            }
            term[mu * n + nu] += sum;
        }
    }
    term
}

/// `Σ_σ T^P_μσ B^P_νσ` with `T^P = B^P D`, as [`super::exchange_general`]
/// forms and adds it.
fn general_term(block: &[f64], n: usize, density: &[f64]) -> Vec<f64> {
    let mut tp = vec![0.0; n * n];
    for mu in 0..n {
        let out = &mut tp[mu * n..(mu + 1) * n];
        for lambda in 0..n {
            let b = block[mu * n + lambda];
            if b == 0.0 {
                continue;
            }
            for (acc, value) in out.iter_mut().zip(&density[lambda * n..(lambda + 1) * n]) {
                *acc += b * value;
            }
        }
    }
    let mut term = vec![0.0; n * n];
    for mu in 0..n {
        let trow = &tp[mu * n..(mu + 1) * n];
        for nu in 0..n {
            let brow = &block[nu * n..(nu + 1) * n];
            let mut sum = 0.0;
            for (a, b) in trow.iter().zip(brow) {
                sum += a * b;
            }
            term[mu * n + nu] += sum;
        }
    }
    term
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::df;
    use qemicore_basis::BasisSet;
    use qemicore_mol::{Atom, Molecule, Point};

    fn fixture(ctx: &Ctx) -> Fitted {
        let mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).expect("O"),
                Atom::new("H", Point::bohr(0.0, 1.43, 1.11)).expect("H"),
                Atom::new("H", Point::bohr(0.0, -1.43, 1.11)).expect("H"),
            ],
            0,
            1,
        )
        .expect("water");
        let basis = BasisSet::build("STO-3G", &mol).expect("basis");
        let aux = BasisSet::build("def2-universal-JKFIT", &mol).expect("aux");
        df::fit(ctx, &basis, &aux).expect("fit")
    }

    fn symmetric(n: usize) -> Matrix<f64> {
        let mut d = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.3 / (1.0 + (i + 2 * j) as f64) - 0.02 * j as f64;
                d.set(i, j, v);
                d.set(j, i, v);
            }
        }
        d
    }

    fn general(n: usize) -> Matrix<f64> {
        let mut d = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                d.set(
                    i,
                    j,
                    0.2 / (1.0 + (2 * i + j) as f64) - 0.03 * (i as f64 - j as f64),
                );
            }
        }
        d
    }

    fn fold(terms: &[Partial], n: usize, nd: usize, parts: Parts) -> Partial {
        let mut total = Partial::zeros(n, nd, parts);
        for term in terms {
            total.add(term).expect("add");
        }
        total
    }

    fn same(a: &Matrix<f64>, b: &Matrix<f64>, what: &str) {
        for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
            assert_eq!(x.to_bits(), y.to_bits(), "{what}: {x:e} vs {y:e}");
        }
    }

    /// The terms folded in `P` order are the in-process contractions to the
    /// bit: Coulomb, the symmetric exchange from the eigen-path and from the
    /// orbitals, and the general exchange.
    #[test]
    fn the_terms_folded_in_order_are_the_in_process_builds() {
        let ctx = Ctx::new();
        let fitted = fixture(&ctx);
        let n = fitted.nbf;
        let (d, g) = (symmetric(n), general(n));
        let all = 0..fitted.naux;

        let factor = Factor::of_density(&ctx, &d, &fitted).expect("factor");
        let factors = [factor];
        let terms = aux_partials(
            &ctx,
            &fitted,
            &[&d],
            Parts::BOTH,
            Exchange::Factors(&factors),
            all.clone(),
        )
        .expect("terms");
        let total = fold(&terms, n, 1, Parts::BOTH);
        let (j, k) = into_matrices(total, Exchange::Factors(&factors))
            .pop()
            .expect("one");
        same(
            &j,
            &super::super::coulomb(&ctx, &d, &fitted).expect("j"),
            "J",
        );
        same(
            &k,
            &super::super::exchange_symmetric(&ctx, &d, &fitted).expect("k"),
            "K",
        );

        let mut c = Matrix::zeros(n, n);
        for i in 0..n {
            for k in 0..n {
                c.set(i, k, 0.1 * ((i * 7 + k * 3) % 11) as f64 - 0.4);
            }
        }
        let orbital = [Factor::of_orbitals(&c, 3, 2.0, &fitted).expect("orbitals")];
        let exchange_only = Parts {
            coulomb: false,
            exchange: true,
        };
        let terms = aux_partials(
            &ctx,
            &fitted,
            &[&d],
            exchange_only,
            Exchange::Factors(&orbital),
            all.clone(),
        )
        .expect("terms");
        let (_, k) = into_matrices(
            fold(&terms, n, 1, exchange_only),
            Exchange::Factors(&orbital),
        )
        .pop()
        .expect("one");
        same(
            &k,
            &super::super::exchange_from_orbitals(&ctx, &c, 3, 2.0, &fitted).expect("k"),
            "K from orbitals",
        );

        let terms = aux_partials(&ctx, &fitted, &[&g], exchange_only, Exchange::General, all)
            .expect("terms");
        let (_, k) = into_matrices(fold(&terms, n, 1, exchange_only), Exchange::General)
            .pop()
            .expect("one");
        same(
            &k,
            &super::super::exchange_general(&ctx, &g, &fitted).expect("k"),
            "general K",
        );
        assert_eq!(fingerprint(&fitted), fingerprint(&fitted.clone()));
    }

    #[test]
    fn a_range_past_the_tensor_and_a_factor_count_mismatch_are_refused() {
        let ctx = Ctx::new();
        let fitted = fixture(&ctx);
        let d = symmetric(fitted.nbf);
        let err = aux_partials(
            &ctx,
            &fitted,
            &[&d],
            Parts::BOTH,
            Exchange::General,
            0..fitted.naux + 1,
        )
        .expect_err("range");
        assert!(matches!(err, QError::InvalidInput { .. }), "{err}");
        let err = aux_partials(
            &ctx,
            &fitted,
            &[&d],
            Parts::BOTH,
            Exchange::Factors(&[]),
            0..1,
        )
        .expect_err("factors");
        assert!(
            err.to_string().contains("0 factors for 1 densities"),
            "{err}"
        );
        assert!(Factor::from_parts(fitted.nbf, vec![0.0; 3], vec![1.0]).is_err());
    }
}
