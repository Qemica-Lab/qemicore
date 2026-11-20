//! The fully analytic G₀W₀ self-energy: the screened interaction resolved
//! into the neutral excitations of the direct RPA.
//!
//! The RPA (Casida) problem without exchange, over the pairs `ia` of the
//! reference, has `A − B = Δ` diagonal and `A + B = Δ + 4K` with
//! `K_{ia,jb} = (ia|jb) = Σ_P L^P_ia L^P_jb`, so it is solved in the
//! symmetric form
//!
//! ```text
//! Δ^{1/2} (Δ + 4K) Δ^{1/2} F_s = Ω_s² F_s ,      (X + Y)_s = Δ^{1/2} F_s / √Ω_s
//! ```
//!
//! with `(X+Y)ᵀ(X−Y) = 1`. Every `Ω_s` is real and positive whenever every
//! `Δ_ia` is: the matrix is `Δ² + 4(Δ^{1/2}L)ᵀ(Δ^{1/2}L)`. The correlation
//! part of `W` then has a pole at each `±Ω_s` with residue built from the
//! transition densities, and the frequency convolution with `G₀` is done in
//! closed form (van Setten, Weigend and Evers 2013):
//!
//! ```text
//! w^s_nm = √2 Σ_ia (nm|ia) (X+Y)^s_ia = √2 Σ_P B^P_nm T^P_s ,  T^P_s = Σ_ia L^P_ia (X+Y)^s_ia
//! Σ^c_nn(ω) = Σ_s [ Σ_i |w^s_ni|² / (ω − ε_i + Ω_s) + Σ_a |w^s_na|² / (ω − ε_a − Ω_s) ]
//! ```
//!
//! The `√2` is the two spins of the closed-shell density. The infinitesimal
//! `∓iη` of the denominators is dropped: only the real part is needed on the
//! real axis away from the poles, and the derivative is closed-form too,
//! `Σ' = −Σ |w|²/(ω − pole)² ≤ 0`, so `1 − Σ'` is at least one and the
//! quasiparticle equation is monotone between poles.
//!
//! Cost: `O((ov)³)` for the dense eigenproblem, which is what limits this to
//! tiny molecules and why [`EXACT_CEILING`] exists.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::mo::{MoTensor, admit};
use super::screening;

/// Most occupied–virtual pairs the dense RPA eigenproblem is formed for.
///
/// `ov²` doubles and an `O((ov)³)` diagonalisation: 1200 pairs is 11.5 MB
/// and a few seconds in a release build. Above it the analytic continuation
/// is the path (refused with that hint).
pub const EXACT_CEILING: usize = 1200;

/// The neutral excitations of the direct RPA and their transition vectors in
/// the auxiliary basis.
#[derive(Debug, Clone)]
pub struct Rpa {
    /// Excitation energies `Ω_s`, ascending, Hartree.
    pub energies: Vec<f64>,
    /// `T^P_s`, row-major `naux × nexc`.
    pub transitions: Vec<f64>,
}

/// Solve the direct RPA over the pairs `i ∈ [first, occupied)`,
/// `a ∈ [occupied, nmo)`.
///
/// # Errors
/// [`QError::Unsupported`] above [`EXACT_CEILING`] pairs;
/// [`QError::InvalidInput`] for a pair gap that is not positive;
/// eigensolver, memory and cancellation errors.
pub fn rpa(
    ctx: &Ctx,
    mo: &MoTensor,
    energies: &[f64],
    first: usize,
    occupied: usize,
) -> Result<Rpa> {
    let gaps = screening::gaps(energies, first, occupied)?;
    let pairs = gaps.len();
    if pairs > EXACT_CEILING {
        return Err(QError::Unsupported {
            what: format!(
                "the fully analytic G0W0 self-energy over {pairs} occupied-virtual pairs \
                 (ceiling {EXACT_CEILING})"
            ),
            hint: Some("use frequency = analytic continuation".into()),
        });
    }
    let naux = mo.naux;
    admit(ctx, 2 * pairs * pairs + 2 * naux * pairs)?;
    let ov = mo.occupied_virtual(first, occupied);
    let roots: Vec<f64> = gaps.iter().map(|d| d.sqrt()).collect();
    // S^P_ia = Δ^{1/2}_ia L^P_ia, so M = Δ² + 4 SᵀS.
    let scaled: Vec<f64> = ov
        .iter()
        .enumerate()
        .map(|(k, l)| l * roots[k % pairs])
        .collect();
    let mut m = Matrix::zeros(pairs, pairs);
    for x in 0..pairs {
        ctx.check_cancelled()?;
        for y in 0..=x {
            let mut sum = 0.0;
            for p in 0..naux {
                sum += scaled[p * pairs + x] * scaled[p * pairs + y];
            }
            let mut value = 4.0 * sum;
            if x == y {
                value += gaps[x] * gaps[x];
            }
            m.set(x, y, value);
            m.set(y, x, value);
        }
    }
    let (squares, vectors) = linalg::eigh(ctx, &m)?;
    let mut energies_out = Vec::with_capacity(pairs);
    for (s, &w2) in squares.iter().enumerate() {
        if !(w2.is_finite() && w2 > 0.0) {
            return Err(QError::Numeric {
                operation: "gw rpa".into(),
                message: format!(
                    "RPA root {s} has omega squared {w2:.3e}; with positive gaps it cannot be \
                     non-positive, so the integrals are not positive semidefinite"
                ),
            });
        }
        energies_out.push(w2.sqrt());
    }
    // T^P_s = Σ_ia L^P_ia Δ^{1/2}_ia F_ia,s / √Ω_s = Σ_ia S^P_ia F_ia,s / √Ω_s
    let mut transitions = vec![0.0; naux * pairs];
    for p in 0..naux {
        ctx.check_cancelled()?;
        let sp = &scaled[p * pairs..(p + 1) * pairs];
        for (s, omega) in energies_out.iter().enumerate() {
            let column = vectors.column(s);
            let dot: f64 = sp.iter().zip(column).map(|(a, b)| a * b).sum();
            transitions[p * pairs + s] = dot / omega.sqrt();
        }
    }
    Ok(Rpa {
        energies: energies_out,
        transitions,
    })
}

/// The poles and residues of `Σ^c_nn(ω)` for one orbital `n`.
#[derive(Debug, Clone)]
pub struct Poles {
    /// Pole positions: `ε_i − Ω_s` for occupied `i`, `ε_a + Ω_s` for virtual.
    pub positions: Vec<f64>,
    /// Residues `|w^s_nm|²`.
    pub residues: Vec<f64>,
}

impl Poles {
    /// The poles of orbital `n`, with `m` over the orbitals from `first` up.
    #[must_use]
    pub fn of(
        mo: &MoTensor,
        rpa: &Rpa,
        energies: &[f64],
        n: usize,
        first: usize,
        occupied: usize,
    ) -> Self {
        let naux = mo.naux;
        let nexc = rpa.energies.len();
        let row = mo.row(n, first);
        let width = mo.nmo - first;
        let mut positions = Vec::with_capacity(width * nexc);
        let mut residues = Vec::with_capacity(width * nexc);
        for k in 0..width {
            let m = first + k;
            for (s, omega) in rpa.energies.iter().enumerate() {
                let mut w = 0.0;
                for p in 0..naux {
                    w += row[p * width + k] * rpa.transitions[p * nexc + s];
                }
                residues.push(2.0 * w * w);
                positions.push(if m < occupied {
                    energies[m] - omega
                } else {
                    energies[m] + omega
                });
            }
        }
        Self {
            positions,
            residues,
        }
    }

    /// `Re Σ^c(ω)` and its derivative.
    #[must_use]
    pub fn evaluate(&self, omega: f64) -> (f64, f64) {
        let mut value = 0.0;
        let mut slope = 0.0;
        for (p, r) in self.positions.iter().zip(&self.residues) {
            let d = omega - p;
            value += r / d;
            slope -= r / (d * d);
        }
        (value, slope)
    }
}
