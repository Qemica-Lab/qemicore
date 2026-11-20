//! Orbital entropies and mutual information of a matrix-product state: the
//! entropy-based active-space diagnostics.
//!
//! # Definitions
//!
//! For a normalised state and an orbital `p`, the one-orbital reduced density
//! matrix `ρ_p` is the state restricted to the four-dimensional Fock space of
//! that orbital. With both particle numbers conserved it is diagonal in the
//! occupation basis, its entries the probabilities `w_p(s)` of finding the
//! orbital empty, singly occupied with either spin, or doubly occupied, and
//! the one-orbital entropy is
//!
//! ```text
//! s(1)_p = − Σ_s w_p(s) ln w_p(s)
//! ```
//!
//! (Legeza and Sólyom 2003). The two-orbital reduced density matrix `ρ_pq`
//! is the state restricted to the sixteen-dimensional Fock space of two
//! orbitals, `s(2)_pq = − tr ρ_pq ln ρ_pq`, and the mutual information is
//!
//! ```text
//! I_pq = ½ ( s(1)_p + s(1)_q − s(2)_pq ) (1 − δ_pq)
//! ```
//!
//! with the factor one half of Rissler, Noack and White (2006). Entropies
//! use the natural logarithm, so `s(1) ≤ ln 4` and `s(2) ≤ ln 16`.
//!
//! # How the two-orbital matrix is obtained
//!
//! Its element between `|a b⟩` and `|a′ b′⟩` is the expectation value of the
//! fermionic operator that takes orbital `p` from `a′` to `a` and orbital
//! `q` from `b′` to `b`. On the Jordan–Wigner chain of sites `i < j` that
//! operator is `|a⟩⟨a′|_i ⊗ P ⊗ |b⟩⟨b′|_j`, where `P` is the fermion parity
//! of every site strictly between the two when the transition on `i` changes
//! the electron number by an odd amount and the identity otherwise. That
//! matrix is the partial trace of the state written in an orbital order
//! where `p` and `q` come first, so its eigenvalues are the eigenvalues of
//! the two-orbital reduced density matrix whatever the order of the chain.
//!
//! Orbitals in everything returned are the caller's orbital labels, not the
//! site positions.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::mps::{Mps, transfer_left, transfer_right};
use crate::numeric::Mat;
use crate::site::{SITE_IDENTITY, SITE_PARITY, SiteTable, occupation, site_transition};
use crate::system::invalid;

/// How far the squared norm of the state may sit from one.
pub const NORM_TOLERANCE: f64 = 1e-8;

/// The most negative eigenvalue of a reduced density matrix accepted as
/// rounding; below it the matrix is refused as not a density matrix.
pub const NEGATIVE_TOLERANCE: f64 = 1e-9;

/// Orbital entropies of a state.
#[derive(Debug, Clone, PartialEq)]
pub struct Entropies {
    /// Number of orbitals.
    pub orbitals: usize,
    /// For each orbital, the probabilities of the local states empty, α, β,
    /// doubly occupied.
    pub occupations: Vec<[f64; 4]>,
    /// `s(1)_p`.
    pub one_orbital: Vec<f64>,
    /// `s(2)_pq`, flat at `p·n + q`, symmetric; the diagonal holds `s(1)_p`.
    pub two_orbital: Vec<f64>,
    /// `I_pq`, flat at `p·n + q`, symmetric with a zero diagonal.
    pub mutual_information: Vec<f64>,
    /// `Σ_p s(1)_p`.
    pub total: f64,
}

/// `− Σ λ ln λ` over the eigenvalues, refusing a negative one that is not
/// rounding.
fn von_neumann(values: &[f64]) -> Result<f64> {
    let mut entropy = 0.0;
    for &value in values {
        if value < -NEGATIVE_TOLERANCE {
            return Err(QError::Numeric {
                operation: "qemicore_stateprep::entropy".into(),
                message: format!("a reduced density matrix has the eigenvalue {value}"),
            });
        }
        if value > 0.0 {
            entropy -= value * value.ln();
        }
    }
    Ok(entropy)
}

fn hadamard_sum(a: &Mat, b: &Mat) -> f64 {
    a.data
        .iter()
        .zip(&b.data)
        .fold(0.0, |acc, (x, y)| acc + x * y)
}

/// Whether the transition `out ← input` on one site changes the electron
/// number by an odd amount, and the change in `(N_α, N_β)`.
fn change(out: usize, input: usize) -> (bool, (i16, i16)) {
    let (a, b) = occupation(out);
    let (c, d) = occupation(input);
    let shift = (i16::from(a) - i16::from(c), i16::from(b) - i16::from(d));
    ((shift.0 + shift.1).rem_euclid(2) == 1, shift)
}

/// The sixteen-by-sixteen reduced density matrix of sites `i < j`, indexed
/// by `a + 4b`.
fn pair_matrix(
    mps: &Mps,
    table: &SiteTable,
    lefts: &[Mat],
    rights: &[Mat],
    i: usize,
    j: usize,
) -> Matrix<f64> {
    let sites = mps.sites();
    let mut rho = Matrix::zeros(16, 16);
    for a in 0..4 {
        for a_in in 0..4 {
            let (odd, shift) = change(a, a_in);
            let mut carried = transfer_left(
                &lefts[i],
                &sites[i],
                &sites[i],
                table.entries(site_transition(a, a_in)),
            );
            let between = if odd { SITE_PARITY } else { SITE_IDENTITY };
            for site in &sites[i + 1..j] {
                carried = transfer_left(&carried, site, site, table.entries(between));
            }
            for b in 0..4 {
                for b_in in 0..4 {
                    let (_, other) = change(b, b_in);
                    if (shift.0 + other.0, shift.1 + other.1) != (0, 0) {
                        continue;
                    }
                    let closed = transfer_left(
                        &carried,
                        &sites[j],
                        &sites[j],
                        table.entries(site_transition(b, b_in)),
                    );
                    rho.set(
                        a + 4 * b,
                        a_in + 4 * b_in,
                        hadamard_sum(&closed, &rights[j + 1]),
                    );
                }
            }
        }
    }
    rho
}

fn symmetrised(rho: &Matrix<f64>) -> Result<Matrix<f64>> {
    let n = rho.rows();
    let mut out = Matrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            let (x, y) = (rho.get(r, c), rho.get(c, r));
            if (x - y).abs() > 1e-8 {
                return Err(QError::Numeric {
                    operation: "qemicore_stateprep::entropy".into(),
                    message: format!(
                        "a two-orbital reduced density matrix is asymmetric by {}",
                        (x - y).abs()
                    ),
                });
            }
            out.set(r, c, 0.5 * (x + y));
        }
    }
    Ok(out)
}

/// One- and two-orbital entropies and the mutual information of `mps`.
///
/// The state must be normalised to [`NORM_TOLERANCE`]; it is refused
/// otherwise and never rescaled. Nothing is assumed about its gauge. The cost
/// is `O(n² χ³)` with a prefactor of a few hundred, from the sixteen local
/// transitions carried between every pair of sites.
///
/// # Errors
/// [`QError::InvalidInput`] for a state that is not normalised;
/// [`QError::Numeric`] if a reduced density matrix comes out asymmetric or
/// with a negative eigenvalue beyond rounding, which a state without
/// conserved particle numbers can produce; [`QError::Cancelled`].
pub fn run(ctx: &Ctx, mps: &Mps) -> Result<Entropies> {
    ctx.check_cancelled()?;
    let n = mps.orbitals();
    let sites = mps.sites();
    let table = SiteTable::new();
    let identity = table.entries(SITE_IDENTITY);
    let mut lefts = vec![Mat::identity(1)];
    for site in sites {
        let next = transfer_left(&lefts[lefts.len() - 1], site, site, identity);
        lefts.push(next);
    }
    let norm = lefts[n].data[0];
    if (norm - 1.0).abs() > NORM_TOLERANCE {
        return Err(invalid(
            "entropy.state",
            format!(
                "the squared norm is {norm}, further than {NORM_TOLERANCE:e} from one; \
                 normalise the state first"
            ),
        ));
    }
    let mut rights = vec![Mat::identity(1); n + 1];
    for k in (0..n).rev() {
        rights[k] = transfer_right(&rights[k + 1], &sites[k], &sites[k], identity);
    }

    let order = mps.ordering();
    let mut out = Entropies {
        orbitals: n,
        occupations: vec![[0.0; 4]; n],
        one_orbital: vec![0.0; n],
        two_orbital: vec![0.0; n * n],
        mutual_information: vec![0.0; n * n],
        total: 0.0,
    };
    for i in 0..n {
        let mut weights = [0.0; 4];
        for (s, weight) in weights.iter_mut().enumerate() {
            let closed = transfer_left(
                &lefts[i],
                &sites[i],
                &sites[i],
                table.entries(site_transition(s, s)),
            );
            *weight = hadamard_sum(&closed, &rights[i + 1]);
        }
        let p = order[i];
        out.occupations[p] = weights;
        out.one_orbital[p] = von_neumann(&weights)?;
        out.two_orbital[p * n + p] = out.one_orbital[p];
    }
    out.total = out.one_orbital.iter().fold(0.0, |acc, s| acc + s);
    for i in 0..n {
        for j in i + 1..n {
            ctx.check_cancelled()?;
            let rho = symmetrised(&pair_matrix(mps, &table, &lefts, &rights, i, j))?;
            let (values, _) = linalg::eigh(ctx, &rho)?;
            let entropy = von_neumann(&values)?;
            let (p, q) = (order[i], order[j]);
            let mutual = 0.5 * (out.one_orbital[p] + out.one_orbital[q] - entropy);
            for (x, y) in [(p, q), (q, p)] {
                out.two_orbital[x * n + y] = entropy;
                out.mutual_information[x * n + y] = mutual;
            }
        }
    }
    Ok(out)
}
