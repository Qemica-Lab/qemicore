//! Evolution under an operator diagonal in the determinants.

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_corr::casci::direct::shared::{SectorSpace, Spin};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::invalid;

/// A real operator diagonal in the occupation numbers,
///
/// ```text
/// D = Σ_p (ε^α_p n_pα + ε^β_p n_pβ)
///   + ½ Σ_pq J^αα_pq n_pα n_qα + ½ Σ_pq J^ββ_pq n_pβ n_qβ
///   + Σ_pq J^αβ_pq n_pα n_qβ,
/// ```
///
/// the sums over all `p, q`, so a diagonal element `J^σσ_pp` adds
/// `½ J^σσ_pp n_pσ`. The same-spin matrices are symmetric; the mixed one
/// need not be, its row index being the α orbital. A Jastrow factor, the
/// number–number layer of a cluster-Jastrow ansatz and the diagonal part of
/// a double-factorised Hamiltonian in its own orbitals are of this form.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagonal {
    /// `ε^α_p`.
    pub alpha: Vec<f64>,
    /// `ε^β_p`.
    pub beta: Vec<f64>,
    /// `J^αα`, symmetric.
    pub alpha_alpha: Matrix<f64>,
    /// `J^ββ`, symmetric.
    pub beta_beta: Matrix<f64>,
    /// `J^αβ`: row α orbital, column β orbital.
    pub alpha_beta: Matrix<f64>,
}

impl Diagonal {
    /// The zero operator over `orbitals` orbitals.
    #[must_use]
    pub fn zeros(orbitals: usize) -> Self {
        Self {
            alpha: vec![0.0; orbitals],
            beta: vec![0.0; orbitals],
            alpha_alpha: Matrix::square(orbitals),
            beta_beta: Matrix::square(orbitals),
            alpha_beta: Matrix::square(orbitals),
        }
    }

    fn check(&self, m: usize) -> Result<()> {
        let square = |a: &Matrix<f64>| a.rows() == m && a.cols() == m;
        if self.alpha.len() != m
            || self.beta.len() != m
            || !square(&self.alpha_alpha)
            || !square(&self.beta_beta)
            || !square(&self.alpha_beta)
        {
            return Err(invalid(
                "diagonal",
                format!("the operator is not over the {m} orbitals of the space"),
            ));
        }
        let finite = self.alpha.iter().chain(&self.beta).all(|v| v.is_finite())
            && self.alpha_alpha.all_finite()
            && self.beta_beta.all_finite()
            && self.alpha_beta.all_finite();
        if !finite {
            return Err(invalid("diagonal", "an entry is not finite".into()));
        }
        for (name, matrix) in [
            ("alpha_alpha", &self.alpha_alpha),
            ("beta_beta", &self.beta_beta),
        ] {
            for p in 0..m {
                for q in 0..p {
                    if matrix.get(p, q).to_bits() != matrix.get(q, p).to_bits() {
                        return Err(invalid(
                            "diagonal",
                            format!("{name} is not symmetric at ({p}, {q})"),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn occupied(mask: u32) -> impl Iterator<Item = usize> {
    let mut bits = mask;
    std::iter::from_fn(move || {
        (bits != 0).then(|| {
            let p = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            p
        })
    })
}

/// The one-spin part of `D` on every string of that spin.
fn same_spin(masks: &[u32], one: &[f64], pair: &Matrix<f64>) -> Vec<f64> {
    masks
        .iter()
        .map(|&mask| {
            let mut value = 0.0;
            for p in occupied(mask) {
                value += one[p];
                for q in occupied(mask) {
                    value += 0.5 * pair.get(p, q);
                }
            }
            value
        })
        .collect()
}

/// `(re, im) ← exp(−i·time·D) (re, im)`.
pub(super) fn evolve(
    ctx: &Ctx,
    space: &SectorSpace,
    re: &mut [f64],
    im: &mut [f64],
    operator: &Diagonal,
    time: f64,
) -> Result<()> {
    ctx.check_cancelled()?;
    let m = space.orbitals();
    operator.check(m)?;
    if !time.is_finite() {
        return Err(invalid("time", format!("{time} is not finite")));
    }
    let (alpha, beta) = (space.strings(Spin::Alpha), space.strings(Spin::Beta));
    let own_alpha = same_spin(alpha, &operator.alpha, &operator.alpha_alpha);
    let own_beta = same_spin(beta, &operator.beta, &operator.beta_beta);
    let nb = beta.len();
    re.par_chunks_mut(nb)
        .zip(im.par_chunks_mut(nb))
        .enumerate()
        .for_each(|(ia, (row_re, row_im))| {
            // What the α string adds for each β orbital that is occupied.
            let mut field = vec![0.0; m];
            for p in occupied(alpha[ia]) {
                for (q, value) in field.iter_mut().enumerate() {
                    *value += operator.alpha_beta.get(p, q);
                }
            }
            for (ib, (x, y)) in row_re.iter_mut().zip(row_im.iter_mut()).enumerate() {
                let mut value = own_alpha[ia] + own_beta[ib];
                for q in occupied(beta[ib]) {
                    value += field[q];
                }
                let (s, c) = (time * value).sin_cos();
                // (x + iy)(c − is)
                (*x, *y) = (*x * c + *y * s, *y * c - *x * s);
            }
        });
    Ok(())
}
