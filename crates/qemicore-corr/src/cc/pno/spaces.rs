//! Pair-specific virtual spaces: pair natural orbitals and the projections
//! between them and the common virtual basis.
//!
//! A [`Space`] is an orthonormal set of `n ≤ v` vectors in the canonical
//! virtual basis, stored as the `v × n` matrix `d`, together with the
//! eigenvalues of the virtual Fock operator projected into it (the vectors are
//! chosen to diagonalise that projection: they are *semicanonical*). Every
//! amplitude block the local methods solve for lives in one such space,
//! `T^{ij} = d t̃^{ij} dᵀ`, and every residual is projected into it,
//! `R̃^{ij} = dᵀ R^{ij} d`. Because `dᵀd = 1` the two operations are a
//! projector pair, and a term that couples two pairs carries the product
//! `d^{ij}ᵀ d^{kl}` — the pair–pair overlap matrix `S^{ij,kl}` of the
//! pair-natural-orbital literature — without that matrix ever being named.
//!
//! # Pair natural orbitals
//!
//! For the pair `ij`, from its semicanonical first-order amplitudes
//! `T^{ij}_ab = (ia|jb) / (f_ii + f_jj − ε_a − ε_b)`:
//!
//! ```text
//! D^{ij} = ( T̃^{ij}ᵀ T^{ij} + T̃^{ij} T^{ij}ᵀ ) / (1 + δ_ij),   T̃ = 4T − 2Tᵀ
//! ```
//!
//! (Neese, Wennmohs and Hansen). `D^{ij}` is symmetric and positive
//! semidefinite; its eigenvectors are the pair natural orbitals and its
//! eigenvalues their occupations. Those with occupation at least the
//! threshold are kept. A threshold of exactly zero keeps every eigenvector,
//! including the ones whose occupation rounding has made slightly negative:
//! that is the limit in which the method must reproduce the canonical one, and
//! a comparison `≥ 0` would silently drop directions there.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

/// An orthonormal subspace of the virtual space, semicanonical.
#[derive(Debug, Clone)]
pub(super) struct Space {
    /// Vectors kept.
    pub(super) n: usize,
    /// `v × n`, row-major `[a·n + p]`.
    pub(super) d: Vec<f64>,
    /// Eigenvalues of the projected virtual Fock operator, ascending.
    pub(super) eps: Vec<f64>,
    /// Occupation the discarded natural orbitals carried.
    pub(super) discarded_occupation: f64,
}

impl Space {
    /// The whole virtual space in its canonical basis.
    pub(super) fn full(ev: &[f64]) -> Self {
        let v = ev.len();
        let mut d = vec![0.0; v * v];
        for a in 0..v {
            d[a * v + a] = 1.0;
        }
        Self {
            n: v,
            d,
            eps: ev.to_vec(),
            discarded_occupation: 0.0,
        }
    }
}

/// The pair density of the module documentation, `v × v` row-major, exactly
/// symmetric.
pub(super) fn pair_density(t: &[f64], v: usize, diagonal: bool) -> Vec<f64> {
    let tilde = |p: usize, q: usize| 4.0 * t[p * v + q] - 2.0 * t[q * v + p];
    let weight = if diagonal { 0.5 } else { 1.0 };
    let mut raw = vec![0.0; v * v];
    for a in 0..v {
        for b in 0..v {
            let mut acc = 0.0;
            for c in 0..v {
                acc += tilde(c, a) * t[c * v + b] + tilde(a, c) * t[b * v + c];
            }
            raw[a * v + b] = weight * acc;
        }
    }
    let mut density = vec![0.0; v * v];
    for a in 0..v {
        for b in 0..v {
            density[a * v + b] = 0.5 * (raw[a * v + b] + raw[b * v + a]);
        }
    }
    density
}

/// The natural orbitals of `density` with occupation at least `cut` (all of
/// them when `cut` is zero), made semicanonical against the virtual Fock
/// diagonal `ev`.
///
/// # Errors
/// Propagates the eigensolver's failures and cancellation.
pub(super) fn natural(ctx: &Ctx, density: &[f64], ev: &[f64], cut: f64) -> Result<Space> {
    let v = ev.len();
    if v == 0 {
        return Ok(Space::full(ev));
    }
    let (occupations, vectors) =
        linalg::eigh(ctx, &Matrix::from_col_major(v, v, density.to_vec())?)?;
    if occupations.iter().any(|n| !n.is_finite()) {
        return Err(QError::Numeric {
            operation: "pno/natural".into(),
            message: "a pair density has a non-finite occupation".into(),
        });
    }
    // Largest occupation first; among equal ones the earlier eigenvector.
    let mut order: Vec<usize> = (0..v).collect();
    order.sort_by(|&p, &q| occupations[q].total_cmp(&occupations[p]).then(p.cmp(&q)));
    let kept: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&p| cut == 0.0 || occupations[p] >= cut)
        .collect();
    let n = kept.len();
    let mut discarded_occupation = 0.0;
    for &p in &order[n..] {
        discarded_occupation += occupations[p];
    }

    // The virtual Fock operator in the kept space, and its eigenvectors.
    let mut fock = Matrix::zeros(n, n);
    for p in 0..n {
        for q in 0..=p {
            let mut acc = 0.0;
            for (a, e) in ev.iter().enumerate() {
                acc += vectors.get(a, kept[p]) * e * vectors.get(a, kept[q]);
            }
            fock.set(p, q, acc);
            fock.set(q, p, acc);
        }
    }
    let (eps, w) = if n == 0 {
        (Vec::new(), Matrix::zeros(0, 0))
    } else {
        linalg::eigh(ctx, &fock)?
    };
    let mut d = vec![0.0; v * n];
    for a in 0..v {
        for q in 0..n {
            let mut acc = 0.0;
            for (p, &column) in kept.iter().enumerate() {
                acc += vectors.get(a, column) * w.get(p, q);
            }
            d[a * n + q] = acc;
        }
    }
    Ok(Space {
        n,
        d,
        eps,
        discarded_occupation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn amplitudes(v: usize, seed: f64) -> Vec<f64> {
        (0..v * v)
            .map(|n| (seed + 0.61 * n as f64).sin() * 0.1)
            .collect()
    }

    /// `D = 4S² + 12 AᵀA` for `T = S + A` split into its symmetric and
    /// antisymmetric parts — a closed form derived independently of the loop
    /// that builds the density, and manifestly positive semidefinite.
    #[test]
    fn the_pair_density_is_four_s_squared_plus_twelve_a_transpose_a() {
        let v = 4;
        let t = amplitudes(v, 0.3);
        let density = pair_density(&t, v, false);
        let s = |a: usize, b: usize| 0.5 * (t[a * v + b] + t[b * v + a]);
        let k = |a: usize, b: usize| 0.5 * (t[a * v + b] - t[b * v + a]);
        for a in 0..v {
            for b in 0..v {
                let mut want = 0.0;
                for c in 0..v {
                    want += 4.0 * s(a, c) * s(c, b) + 12.0 * k(c, a) * k(c, b);
                }
                assert!((density[a * v + b] - want).abs() < 1e-14, "{a} {b}");
            }
        }
        // A diagonal pair's amplitudes are symmetric and its density is 2T².
        let mut symmetric = t.clone();
        for a in 0..v {
            for b in 0..v {
                symmetric[a * v + b] = s(a, b);
            }
        }
        let diagonal = pair_density(&symmetric, v, true);
        for a in 0..v {
            for b in 0..v {
                let mut want = 0.0;
                for c in 0..v {
                    want += 2.0 * s(a, c) * s(c, b);
                }
                assert!((diagonal[a * v + b] - want).abs() < 1e-14);
            }
        }
    }

    /// `dᵀ M d` for a `v × v` row-major matrix.
    fn project(space: &Space, v: usize, full: &[f64]) -> Vec<f64> {
        let n = space.n;
        let mut out = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                let mut acc = 0.0;
                for a in 0..v {
                    for b in 0..v {
                        acc += space.d[a * n + p] * full[a * v + b] * space.d[b * n + q];
                    }
                }
                out[p * n + q] = acc;
            }
        }
        out
    }

    /// The natural orbitals of a density: complete and canonical at a zero
    /// threshold, and at a threshold between two occupations orthonormal,
    /// semicanonical and short of the trace by what was discarded.
    #[test]
    fn natural_orbitals_are_orthonormal_and_semicanonical() {
        let ctx = Ctx::new();
        let v = 5;
        let ev: Vec<f64> = (0..v).map(|a| 0.5 + 0.3 * a as f64).collect();
        let density = pair_density(&amplitudes(v, 1.1), v, false);

        // Zero threshold: every vector kept.
        let all = natural(&ctx, &density, &ev, 0.0).expect("space");
        assert_eq!(all.n, v);
        // The Fock eigenvalues of the whole space are the canonical ones.
        for (x, y) in all.eps.iter().zip(&ev) {
            assert!((x - y).abs() < 1e-12);
        }

        // A threshold between two occupations: the kept vectors are
        // orthonormal, the projected Fock operator is diagonal, and the
        // discarded occupation is what the trace is missing.
        let (mut occupations, _) = linalg::eigh(
            &ctx,
            &Matrix::from_col_major(v, v, density.clone()).expect("matrix"),
        )
        .expect("eigh");
        occupations.sort_by(|a, b| b.total_cmp(a));
        let cut = 0.5 * (occupations[1] + occupations[2]);
        let some = natural(&ctx, &density, &ev, cut).expect("space");
        assert_eq!(some.n, 2);
        assert!(
            (some.discarded_occupation - occupations[2..].iter().fold(0.0, |a, b| a + b)).abs()
                < 1e-13
        );
        let mut fock = vec![0.0; v * v];
        let mut identity = vec![0.0; v * v];
        for a in 0..v {
            fock[a * v + a] = ev[a];
            identity[a * v + a] = 1.0;
        }
        let (f, one) = (project(&some, v, &fock), project(&some, v, &identity));
        for p in 0..2 {
            for q in 0..2 {
                let delta = if p == q { 1.0 } else { 0.0 };
                assert!((one[p * 2 + q] - delta).abs() < 1e-13);
                assert!((f[p * 2 + q] - delta * some.eps[p]).abs() < 1e-13);
            }
        }
    }
}
