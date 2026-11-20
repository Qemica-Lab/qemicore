//! The dynamical matrix at a wave vector, and its modes.
//!
//! ```text
//! D_κα,κ′β(q) = (m_κ m_κ′)^(-1/2) Σ_l Φ_αβ(0κ; lκ′) e^{i q·R_l}
//! ```
//!
//! The phase carries the lattice translation `R_l` only, not the positions of
//! the atoms inside the cell, so `D(q + G) = D(q)` for a reciprocal lattice
//! vector `G` and an eigenvector `e_κα` describes the displacement
//! `u_κα(l) ∝ m_κ^(-1/2) e_κα e^{i q·R_l}`. The other common convention puts
//! `e^{i q·(r_κ′ − r_κ)}` in the phase; the frequencies are the same and the
//! eigenvectors differ by the factor `e^{i q·r_κ}`.
//!
//! The sum over `l` runs over the atoms of the supercell, each force constant
//! shared among the pair's nearest images as [`super::images`] describes. The
//! wave vector is in reduced coordinates of the primitive reciprocal lattice,
//! `q = Σ_i q_i b_i` with `b_i · a_j = 2π δ_ij`, so `q · R_l = 2π Σ_i q_i l_i`.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::ELECTRON_MASSES_PER_U;
use qemicore_common::{QError, Result};
use qemicore_tensor::complex::Complex;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

use super::force_constants::ForceConstants;

/// Largest Hermiticity defect of the Fourier sum that is averaged away,
/// relative to the largest force constant over the smallest mass — the scale
/// of the terms of the sum, which unlike the sum itself does not vanish at
/// the zone centre. Above it [`matrix`] refuses.
///
/// The force constants are index-symmetric bit for bit and an atom pair and
/// its transpose have mirrored nearest images, so the sum is Hermitian to
/// round-off. A larger defect means those image sets disagree, and averaging
/// the two triangles would then hide a wrong phase instead of removing noise.
pub const HERMITIAN_TOLERANCE: f64 = 1e-9;

/// The modes at one wave vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Modes {
    /// Wave vector, reduced coordinates of the primitive reciprocal lattice.
    pub q: [f64; 3],
    /// Whether `q` is commensurate with the supercell, so that the modes are
    /// those of the crystal the engine describes and not an interpolation.
    pub exact: bool,
    /// Eigenvalues `ω²` of the dynamical matrix, ascending, in atomic units
    /// (Hartree per Bohr² per electron mass).
    pub eigenvalues: Vec<f64>,
    /// Frequencies `ħω` in Hartree, ascending, `3 N_prim` of them. An
    /// imaginary frequency — a negative eigenvalue — is reported as a
    /// **negative** number, `−√|ω²|`, as [`crate::vibrations`] does.
    pub frequencies: Vec<f64>,
    /// Eigenvectors in columns, in the order of the frequencies, rows indexed
    /// `3κ + α`; orthonormal, and mass-weighted as the module documentation
    /// says. Within a degenerate set the basis is the eigensolver's.
    pub eigenvectors: Matrix<Complex>,
    /// Largest `|D_ij − D_ji*|` of the Fourier sum before the two triangles
    /// were averaged, in the units of the eigenvalues. Round-off: a defect
    /// above [`HERMITIAN_TOLERANCE`] of the scale of the sum's terms is
    /// refused.
    pub hermitian_defect: f64,
    /// What these modes do not contain.
    pub omitted: Vec<String>,
}

/// The dynamical matrix at `q` in atomic units, exactly Hermitian, and the
/// Hermiticity defect of the Fourier sum it was averaged from.
///
/// # Errors
/// [`QError::InvalidInput`] for a non-finite wave vector; [`QError::Numeric`]
/// when the Fourier sum is not Hermitian to [`HERMITIAN_TOLERANCE`].
pub fn matrix(force_constants: &ForceConstants, q: [f64; 3]) -> Result<(Matrix<Complex>, f64)> {
    if !q.iter().all(|x| x.is_finite()) {
        return Err(QError::InvalidInput {
            field: "phonons.q".into(),
            message: "non-finite wave vector".into(),
        });
    }
    let primitive = force_constants.primitive_atoms();
    let n = 3 * primitive;
    let mut sum = vec![Complex::ZERO; n * n];
    for home in 0..primitive {
        for (other, image) in force_constants.supercell.images.iter().enumerate() {
            let phase = mean_phase(force_constants.images(home, other), q);
            let block = force_constants.block(home, other);
            for alpha in 0..3 {
                for beta in 0..3 {
                    let slot = &mut sum[(3 * home + alpha) * n + 3 * image.primitive + beta];
                    slot.re += block[alpha][beta] * phase.re;
                    slot.im += block[alpha][beta] * phase.im;
                }
            }
        }
    }
    let masses: Vec<f64> = force_constants
        .masses
        .iter()
        .map(|m| m * ELECTRON_MASSES_PER_U)
        .collect();
    let mut out = Matrix::zeros(n, n);
    let mut defect = 0.0_f64;
    for i in 0..n {
        for j in i..n {
            let (upper, lower) = (sum[i * n + j], sum[j * n + i]);
            let scale = 1.0 / (masses[i / 3] * masses[j / 3]).sqrt();
            defect =
                defect.max((upper.re - lower.re).abs().max((upper.im + lower.im).abs()) * scale);
            let re = 0.5 * (upper.re + lower.re) * scale;
            let im = if i == j {
                0.0
            } else {
                0.5 * (upper.im - lower.im) * scale
            };
            out.set(i, j, Complex::new(re, im));
            out.set(j, i, Complex::new(re, -im));
        }
    }
    let lightest = masses.iter().copied().fold(f64::INFINITY, f64::min);
    let scale = force_constants.truncation.largest / lightest;
    if defect > HERMITIAN_TOLERANCE * scale {
        return Err(QError::Numeric {
            operation: "phonon dynamical matrix".into(),
            message: format!(
                "the Fourier sum of the force constants is not Hermitian: defect {defect:e} \
                 against terms of size {scale:e}; the nearest images of an atom pair and of its \
                 transpose disagree"
            ),
        });
    }
    Ok((out, defect))
}

/// Diagonalise the dynamical matrix at `q`.
///
/// # Errors
/// As [`matrix`], and whatever [`hermitian::eigh`] returns: memory admission,
/// cancellation, or a failure to converge.
pub fn solve(ctx: &Ctx, force_constants: &ForceConstants, q: [f64; 3]) -> Result<Modes> {
    let (dynamical, hermitian_defect) = matrix(force_constants, q)?;
    let (eigenvalues, eigenvectors) = hermitian::eigh(ctx, &dynamical)?;
    let frequencies = eigenvalues.iter().map(|value| frequency(*value)).collect();
    Ok(Modes {
        q,
        exact: force_constants.supercell.is_commensurate(q),
        eigenvalues,
        frequencies,
        eigenvectors,
        hermitian_defect,
        omitted: super::omitted(),
    })
}

/// `ħω` in Hartree from an eigenvalue `ω²` in atomic units, negative when
/// imaginary.
#[must_use]
pub fn frequency(eigenvalue: f64) -> f64 {
    let magnitude = eigenvalue.abs().sqrt();
    if eigenvalue < 0.0 {
        -magnitude
    } else {
        magnitude
    }
}

/// The mean of `e^{2πi q·l}` over a pair's nearest images.
fn mean_phase(translations: &[[i32; 3]], q: [f64; 3]) -> Complex {
    let mut phase = Complex::ZERO;
    for l in translations {
        let angle = std::f64::consts::TAU
            * (q[0] * f64::from(l[0]) + q[1] * f64::from(l[1]) + q[2] * f64::from(l[2]));
        phase.re += angle.cos();
        phase.im += angle.sin();
    }
    let weight = 1.0 / translations.len() as f64;
    Complex::new(phase.re * weight, phase.im * weight)
}
