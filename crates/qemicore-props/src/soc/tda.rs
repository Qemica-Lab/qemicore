//! One-electron operator matrix elements between a closed-shell determinant
//! and its spin-adapted single excitations, in closed form.
//!
//! A state is `Σ_{ia} X_ia Σ_{σ'σ} c_{σ'σ} a†_{aσ} a_{iσ'} |0⟩`: one real
//! spatial vector `X` (indexed `i · n_virtual + a`) and a 2 × 2 spin pattern
//! `c` (row: the spin removed from `i`, column: the spin put into `a`):
//!
//! | state | nonzero `c` |
//! |---|---|
//! | singlet | `c_αα = c_ββ = 1/√2` |
//! | triplet `M = +1` | `c_βα = −1` |
//! | triplet `M = 0` | `c_αα = 1/√2`, `c_ββ = −1/√2` |
//! | triplet `M = −1` | `c_αβ = 1` |
//!
//! — the Condon–Shortley phases: `S₊|T, 0⟩ = √2 |T, +1⟩`. For a one-electron
//! operator `F = Σ f_{PQ} a†_P a_Q` over spin orbitals with
//! `f_{(pσ)(qτ)} = h_pq M_στ`,
//!
//! ```text
//! ⟨Φ_I^A|F|Φ_J^B⟩ = δ_IJ f_AB − δ_AB f_JI + δ_IJ δ_AB ⟨0|F|0⟩
//! ⟨0|F|Φ_J^B⟩ = f_JB,   ⟨Φ_I^A|F|0⟩ = f_AI,   ⟨0|F|0⟩ = Σ_k h_kk tr M
//! ```
//!
//! and with the patterns factored out every element is a spatial
//! contraction times a spin trace:
//!
//! ```text
//! ⟨n|F|m⟩ = P tr(c̄ⁿ M cᵐᵀ) − Q tr(cᵐᵀ M c̄ⁿ) + ⟨0|F|0⟩ (Xⁿ·Xᵐ) tr(c̄ⁿ cᵐᵀ)
//! P = Σ_iab Xⁿ_ia h_ab Xᵐ_ib,   Q = Σ_ija Xⁿ_ia h_ji Xᵐ_ja
//! ```
//!
//! The determinant engine computes the same elements by brute force over
//! occupation strings; a test holds the two to each other.

use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;

use super::spin::SpinMatrix;

/// The spin pattern of one component.
pub(crate) type Pattern = [[Complex; 2]; 2];

/// Patterns of a singlet and of the triplet components `M = +1, 0, −1`.
pub(crate) fn singlet() -> Pattern {
    let s = Complex::real(std::f64::consts::FRAC_1_SQRT_2);
    [[s, Complex::ZERO], [Complex::ZERO, s]]
}

pub(crate) fn triplet(m: i64) -> Pattern {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let z = Complex::ZERO;
    match m {
        1 => [[z, z], [Complex::real(-1.0), z]],
        0 => [[Complex::real(s), z], [z, Complex::real(-s)]],
        _ => [[z, Complex::real(1.0)], [z, z]],
    }
}

/// `Σ_στ a_στ b_στ`-type traces, written out.
fn product(a: &Pattern, b: &Pattern) -> Pattern {
    let mut out = [[Complex::ZERO; 2]; 2];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            for (k, bk) in b.iter().enumerate() {
                *value += a[i][k] * bk[j];
            }
        }
    }
    out
}

fn conjugate(a: &Pattern) -> Pattern {
    [
        [a[0][0].conj(), a[0][1].conj()],
        [a[1][0].conj(), a[1][1].conj()],
    ]
}

fn transpose(a: &Pattern) -> Pattern {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

fn trace(a: &Pattern) -> Complex {
    a[0][0] + a[1][1]
}

/// Spatial contractions of one real operator over the excitation vectors,
/// precomputed so that a pair costs `O(o v)`.
pub(crate) struct Contractions {
    /// `Σ_b h_ab Xᵐ_ib` per state `m`.
    virtual_images: Vec<Vec<f64>>,
    /// `Σ_j h_ji Xᵐ_ja` per state `m`.
    occupied_images: Vec<Vec<f64>>,
    /// `Σ_jb Xᵐ_jb h_jb` per state.
    to_excited: Vec<f64>,
    /// `Σ_ia Xⁿ_ia h_ai` per state.
    from_excited: Vec<f64>,
    /// `Σ_k h_kk` over the occupied orbitals.
    occupied_trace: f64,
}

impl Contractions {
    pub(crate) fn new(h: &Matrix<f64>, occupied: usize, virtuals: usize, x: &[&[f64]]) -> Self {
        let (o, v) = (occupied, virtuals);
        let mut virtual_images = Vec::with_capacity(x.len());
        let mut occupied_images = Vec::with_capacity(x.len());
        let mut to_excited = Vec::with_capacity(x.len());
        let mut from_excited = Vec::with_capacity(x.len());
        for xm in x {
            let mut vi = vec![0.0; o * v];
            let mut oi = vec![0.0; o * v];
            let (mut to, mut from) = (0.0, 0.0);
            for i in 0..o {
                for a in 0..v {
                    let mut acc = 0.0;
                    for b in 0..v {
                        acc += h.get(o + a, o + b) * xm[i * v + b];
                    }
                    vi[i * v + a] = acc;
                    let mut acc = 0.0;
                    for j in 0..o {
                        acc += h.get(j, i) * xm[j * v + a];
                    }
                    oi[i * v + a] = acc;
                    to += xm[i * v + a] * h.get(i, o + a);
                    from += xm[i * v + a] * h.get(o + a, i);
                }
            }
            virtual_images.push(vi);
            occupied_images.push(oi);
            to_excited.push(to);
            from_excited.push(from);
        }
        Self {
            virtual_images,
            occupied_images,
            to_excited,
            from_excited,
            occupied_trace: (0..o).map(|k| h.get(k, k)).sum(),
        }
    }
}

/// One component: the ground determinant, or excitation vector `state` with
/// a spin pattern.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Component {
    Ground,
    Excited { state: usize, pattern: Pattern },
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `⟨bra|F|ket⟩` for `f = h ⊗ M`, `h` given through its contractions over
/// the excitation vectors `x`.
pub(crate) fn element(
    c: &Contractions,
    x: &[&[f64]],
    spin: &SpinMatrix,
    bra: &Component,
    ket: &Component,
) -> Complex {
    let reference = Complex::real(c.occupied_trace) * trace(spin);
    match (bra, ket) {
        (Component::Ground, Component::Ground) => reference,
        (Component::Ground, Component::Excited { state, pattern }) => {
            // Σ_{ρ'ρ} c_{ρ'ρ} M_{ρ'ρ}
            let mut s = Complex::ZERO;
            for r in 0..2 {
                for t in 0..2 {
                    s += pattern[r][t] * spin[r][t];
                }
            }
            Complex::real(c.to_excited[*state]) * s
        }
        (Component::Excited { state, pattern }, Component::Ground) => {
            // Σ_{σ'σ} c̄_{σ'σ} M_{σσ'}
            let mut s = Complex::ZERO;
            for r in 0..2 {
                for t in 0..2 {
                    s += pattern[r][t].conj() * spin[t][r];
                }
            }
            Complex::real(c.from_excited[*state]) * s
        }
        (
            Component::Excited {
                state: n,
                pattern: cn,
            },
            Component::Excited {
                state: m,
                pattern: cm,
            },
        ) => {
            let bar = conjugate(cn);
            let cmt = transpose(cm);
            let p = dot(x[*n], &c.virtual_images[*m]);
            let q = dot(x[*n], &c.occupied_images[*m]);
            let overlap = dot(x[*n], x[*m]);
            let t1 = trace(&product(&product(&bar, spin), &cmt));
            let t2 = trace(&product(&product(&cmt, spin), &bar));
            let t3 = trace(&product(&bar, &cmt));
            Complex::real(p) * t1 - Complex::real(q) * t2 + reference * Complex::real(overlap) * t3
        }
    }
}
