//! The eigenproblems of the Bethe–Salpeter Hamiltonian and the poles of the
//! macroscopic dielectric function they give.
//!
//! # Tamm–Dancoff
//!
//! `A V = V Ω`, `A` Hermitian, refused unless positive definite. The
//! resonant poles `+Ω_S` carry `|D_S|²` with `D_S = Σ_t V_{tS}* d_t*`, and
//! the antiresonant mirror poles `−Ω_S` carry `−|D_S|²`.
//!
//! # Full problem
//!
//! With complex Bloch states `A` is Hermitian and `B` complex symmetric, and
//! the equation is `σ_z M Z = ω Z` with the Hermitian
//! `M = [[A, B], [B*, A*]]` and `σ_z = diag(1, −1)`. For `M` positive
//! definite (refused otherwise, as the molecular module refuses `A ± B`),
//! `M^{1/2} σ_z M^{1/2} F = ω F` is Hermitian and similar to `σ_z M`, so it
//! has the same real spectrum `±Ω_S`; `Z = M^{-1/2} F` and
//! `Z† σ_z Z = 1/ω`. This is the complex generalisation of the molecular
//! `(A − B)^{1/2} (A + B) (A − B)^{1/2}` of [`qemicore_corr::bse`], which
//! needs real `A` and `B`. The response to the perturbation vector
//! `z = (d*, −d)` is `z† (M − ω σ_z)⁻¹ z = Σ_s |F_s† M^{-1/2} z|² ω_s/(ω_s − ω)`
//! over all `2N` eigenpairs: every pole `ω_s` carries the strength
//! `ω_s |F_s† M^{-1/2} z|²`, and the static limit is `z† M⁻¹ z`.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;

use crate::{
    CMatrix,
    linear::{eigh, mul, numeric, rebuild},
};

/// One pole of the macroscopic dielectric function, Cartesian strengths.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pole {
    pub(super) frequency: f64,
    pub(super) strength: [f64; 3],
}

/// The solved problem.
pub(super) struct Solved {
    /// Excitation energies, ascending, `N` of them.
    pub(super) energies: Vec<f64>,
    /// The resonant amplitudes `X` of each excitation, in columns.
    pub(super) amplitudes: CMatrix,
    /// Every pole with its strength (resonant and antiresonant).
    pub(super) poles: Vec<Pole>,
    /// The squared dipole `|D_S|²` (Tamm–Dancoff) or `ω_S |F† M^{-1/2} z|²`
    /// (full) of each excitation, Cartesian, Bohr².
    pub(super) dipoles: Vec<[f64; 3]>,
    /// Lowest eigenvalue of `A` (Tamm–Dancoff) or `M` (full), Hartree.
    pub(super) stability: f64,
}

fn unstable(kind: &str, lowest: f64) -> QError {
    QError::ScfUnstable {
        kind: format!("periodic BSE: {kind}"),
        lowest_eigenvalue: lowest,
    }
}

/// `|Σ_t V_t d_t|²` per component, `V` column `s` of `vectors`: the squared
/// modulus of `Σ_t V_t* d_t*`.
fn projection(vectors: &CMatrix, s: usize, dipoles: &[[Complex; 3]]) -> [f64; 3] {
    std::array::from_fn(|a| {
        let mut total = Complex::ZERO;
        for (t, d) in dipoles.iter().enumerate() {
            total += vectors.get(t, s) * d[a];
        }
        total.norm_sqr()
    })
}

/// The Tamm–Dancoff problem of the Hermitian `a` with transition dipoles
/// `dipoles` (`None` for a dark kernel).
pub(super) fn tamm_dancoff(
    ctx: &Ctx,
    a: &CMatrix,
    dipoles: Option<&[[Complex; 3]]>,
) -> Result<Solved> {
    let (energies, vectors) = eigh(ctx, a)?;
    let lowest = energies.first().copied().unwrap_or(f64::NAN);
    if lowest.is_nan() || lowest <= 0.0 {
        return Err(unstable(
            "the resonant block A is not positive definite (Tamm-Dancoff)",
            lowest,
        ));
    }
    let mut poles = Vec::new();
    let mut squared = Vec::with_capacity(energies.len());
    for (s, &omega) in energies.iter().enumerate() {
        let strength = dipoles.map_or([0.0; 3], |d| projection(&vectors, s, d));
        squared.push(strength);
        poles.push(Pole {
            frequency: omega,
            strength,
        });
        poles.push(Pole {
            frequency: -omega,
            strength: strength.map(|x| -x),
        });
    }
    Ok(Solved {
        energies,
        amplitudes: vectors,
        poles,
        dipoles: squared,
        stability: lowest,
    })
}

/// The full problem of `a` (Hermitian) and `b` (complex symmetric).
#[allow(clippy::needless_range_loop)] // Block matrices are indexed by row and column.
pub(super) fn full(
    ctx: &Ctx,
    a: &CMatrix,
    b: &CMatrix,
    dipoles: Option<&[[Complex; 3]]>,
) -> Result<Solved> {
    let n = a.rows();
    let mut m = CMatrix::zeros(2 * n, 2 * n);
    for j in 0..n {
        for i in 0..n {
            m.set(i, j, a.get(i, j));
            m.set(i, n + j, b.get(i, j));
            m.set(n + i, j, b.get(i, j).conj());
            m.set(n + i, n + j, a.get(i, j).conj());
        }
    }
    let (values, vectors) = eigh(ctx, &m)?;
    let lowest = values.first().copied().unwrap_or(f64::NAN);
    if lowest.is_nan() || lowest <= 0.0 {
        return Err(unstable(
            "[[A, B], [B*, A*]] is not positive definite (full problem; Tamm-Dancoff remains available)",
            lowest,
        ));
    }
    let root = rebuild(&values, &vectors, |x| Complex::real(x.sqrt()));
    let inverse_root = rebuild(&values, &vectors, |x| Complex::real(1.0 / x.sqrt()));
    let mut signed = root.clone();
    for j in 0..2 * n {
        for i in n..2 * n {
            signed.set(i, j, Complex::ZERO - root.get(i, j));
        }
    }
    let reduced = mul(&root, &signed);
    let (omegas, f) = eigh(ctx, &reduced)?;
    // The spectrum is ±Ω: the upper half is the excitations.
    for s in 0..n {
        let (low, high) = (omegas[n - 1 - s], omegas[n + s]);
        if !(high > 0.0 && (low + high).abs() <= 1e-8 * high.max(1.0)) {
            return Err(numeric(
                "qemicore_wannier::bse full",
                format!(
                    "the reduced problem is not symmetric about zero: eigenvalues {low:e} and {high:e}"
                ),
            ));
        }
    }
    let y = mul(&inverse_root, &f);
    // z = (d*, −d) per Cartesian component.
    let vectors_z: Option<[Vec<Complex>; 3]> = dipoles.map(|d| {
        std::array::from_fn(|c| {
            d.iter()
                .map(|x| x[c].conj())
                .chain(d.iter().map(|x| Complex::ZERO - x[c]))
                .collect()
        })
    });
    let mut poles = Vec::with_capacity(2 * n);
    let mut strengths = vec![[0.0; 3]; 2 * n];
    if let Some(z) = &vectors_z {
        for s in 0..2 * n {
            let strength: [f64; 3] = std::array::from_fn(|c| {
                let mut total = Complex::ZERO;
                for i in 0..2 * n {
                    total += y.get(i, s).conj() * z[c][i];
                }
                omegas[s] * total.norm_sqr()
            });
            strengths[s] = strength;
        }
    }
    for s in 0..2 * n {
        poles.push(Pole {
            frequency: omegas[s],
            strength: strengths[s],
        });
    }
    let mut amplitudes = CMatrix::zeros(n, n);
    for s in 0..n {
        let scale = omegas[n + s].sqrt();
        for i in 0..n {
            amplitudes.set(i, s, y.get(i, n + s).scale(scale));
        }
    }
    Ok(Solved {
        energies: omegas[n..].to_vec(),
        amplitudes,
        poles,
        dipoles: strengths[n..].to_vec(),
        stability: lowest,
    })
}

/// The poles of independent transitions `gaps` with dipoles `dipoles`.
pub(super) fn independent(gaps: &[f64], dipoles: &[[Complex; 3]]) -> Vec<Pole> {
    let mut poles = Vec::with_capacity(2 * gaps.len());
    for (&gap, d) in gaps.iter().zip(dipoles) {
        let strength = d.map(Complex::norm_sqr);
        poles.push(Pole {
            frequency: gap,
            strength,
        });
        poles.push(Pole {
            frequency: -gap,
            strength: strength.map(|x| -x),
        });
    }
    poles
}

/// `ε₂(ω) = (8π/Ω_sc) Σ_p s_p η/((ω_p − ω)² + η²)` on `frequencies`.
pub(super) fn imaginary_part(
    poles: &[Pole],
    frequencies: &[f64],
    broadening: f64,
    supercell_volume: f64,
) -> Vec<[f64; 3]> {
    let prefactor = 8.0 * std::f64::consts::PI / supercell_volume;
    frequencies
        .iter()
        .map(|&omega| {
            let mut out = [0.0; 3];
            for pole in poles {
                let shift = pole.frequency - omega;
                let lorentzian = broadening / (shift * shift + broadening * broadening);
                for (slot, s) in out.iter_mut().zip(pole.strength) {
                    *slot += s * lorentzian;
                }
            }
            out.map(|x| prefactor * x)
        })
        .collect()
}

/// `ε₁(0) = 1 + (8π/Ω_sc) Σ_p s_p/ω_p`.
pub(super) fn static_part(poles: &[Pole], supercell_volume: f64) -> [f64; 3] {
    let prefactor = 8.0 * std::f64::consts::PI / supercell_volume;
    let mut out = [0.0; 3];
    for pole in poles {
        for (slot, s) in out.iter_mut().zip(pole.strength) {
            *slot += s / pole.frequency;
        }
    }
    out.map(|x| 1.0 + prefactor * x)
}
