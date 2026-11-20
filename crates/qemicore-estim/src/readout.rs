//! Reduced density matrices in the array layouts the classical stack reads.
//!
//! The classical side holds real matrices over **spatial** orbitals, one
//! block per spin, and this module is the seam between that and the complex
//! spin-orbital matrices of [`crate::rdm`].
//!
//! ```text
//! alpha[p·m + q] = ⟨a†_qα a_pα⟩        beta[p·m + q] = ⟨a†_qβ a_pβ⟩
//! two[((p·m + q)·m + r)·m + s] = Σ_στ ⟨a†_pσ a†_rτ a_sτ a_qσ⟩
//! ```
//!
//! The one-particle blocks are flat, row-major, with `D[p,q] = ⟨a†_q a_p⟩`:
//! the convention of `qemicore_corr::casci::OneParticleDensity`, whose `alpha`
//! and `beta` matrices these are, and whose sum is the spin-summed density
//! `qemicore_props` contracts with one-body operators. The two-particle array
//! is the spin-summed matrix in chemists' ordering, so that
//! `E = Σ h_pq (alpha + beta)[q·m + p] + ½ Σ (pq|rs) two[pqrs]`.
//!
//! # What the layout cannot hold
//!
//! A real, spin-blocked layout has no place for imaginary parts or for the
//! α–β blocks `⟨a†_qβ a_pα⟩`. For an **exact** matrix these must vanish — a
//! state with complex amplitudes, or one that mixes `S_z` sectors, is refused
//! above [`EXACT_TOLERANCE`], never projected. For an **estimated** matrix
//! they are noise around zero and cannot be refused on, so the largest
//! dropped magnitude is returned in [`Dropped`] next to the largest standard
//! error among the dropped components, for the caller to compare.

use qemicore_common::{QError, Result};

use crate::rdm::{OneRdm, TwoRdm};

/// Largest imaginary or spin-mixing component an exact matrix may carry into
/// the real, spin-blocked layout.
pub const EXACT_TOLERANCE: f64 = 1e-10;

/// What a real, spin-blocked layout left out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dropped {
    /// Largest imaginary part among the same-spin entries.
    pub max_imaginary: f64,
    /// Largest magnitude among the α–β entries.
    pub max_spin_mixing: f64,
    /// Largest standard error among the dropped components; zero for an
    /// exact matrix.
    pub max_standard_error: f64,
}

/// The one-particle matrix per spin over spatial orbitals.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialOneRdm {
    /// Number of spatial orbitals `m`.
    pub orbitals: usize,
    /// `alpha[p·m + q] = ⟨a†_qα a_pα⟩`.
    pub alpha: Vec<f64>,
    /// `beta[p·m + q] = ⟨a†_qβ a_pβ⟩`.
    pub beta: Vec<f64>,
    /// Standard error of each `alpha` entry; zeros for an exact matrix.
    pub alpha_error: Vec<f64>,
    /// Standard error of each `beta` entry; zeros for an exact matrix.
    pub beta_error: Vec<f64>,
    /// What the layout could not hold.
    pub dropped: Dropped,
}

/// The spin-summed two-particle matrix over spatial orbitals,
/// `Σ_στ ⟨a†_pσ a†_rτ a_sτ a_qσ⟩` at `((p·m + q)·m + r)·m + s`.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialTwoRdm {
    /// Number of spatial orbitals `m`.
    pub orbitals: usize,
    /// The elements.
    pub values: Vec<f64>,
    /// Standard error of each element; zeros for an exact matrix.
    pub errors: Vec<f64>,
}

impl SpatialTwoRdm {
    /// The zero matrix on `orbitals` spatial orbitals.
    #[must_use]
    pub fn zeros(orbitals: usize) -> Self {
        Self {
            orbitals,
            values: vec![0.0; orbitals.pow(4)],
            errors: vec![0.0; orbitals.pow(4)],
        }
    }
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "readout".into(),
        message,
    }
}

fn check_one(one: &OneRdm) -> Result<usize> {
    let n = one.spin_orbitals;
    if n == 0 || !n.is_multiple_of(2) || one.re.len() != n * n || one.im.len() != n * n {
        return Err(invalid(format!(
            "a one-particle matrix on {n} spin orbitals with {} entries is malformed",
            one.re.len()
        )));
    }
    Ok(n)
}

/// The per-spin spatial blocks of a one-particle matrix.
///
/// With `error` absent the matrix is taken as exact; with it, as an estimate
/// whose component standard errors `error` holds in the same layout.
///
/// # Errors
/// [`QError::InvalidInput`] for malformed or mismatched matrices;
/// [`QError::Unsupported`] for an exact matrix with an imaginary or
/// spin-mixing component above [`EXACT_TOLERANCE`].
pub fn spatial_one(one: &OneRdm, error: Option<&OneRdm>) -> Result<SpatialOneRdm> {
    let n = check_one(one)?;
    if let Some(error) = error
        && (check_one(error)? != n)
    {
        return Err(invalid(
            "the standard errors are on a different register from the matrix".into(),
        ));
    }
    let m = n / 2;
    let mut out = SpatialOneRdm {
        orbitals: m,
        alpha: vec![0.0; m * m],
        beta: vec![0.0; m * m],
        alpha_error: vec![0.0; m * m],
        beta_error: vec![0.0; m * m],
        dropped: Dropped {
            max_imaginary: 0.0,
            max_spin_mixing: 0.0,
            max_standard_error: 0.0,
        },
    };
    for i in 0..n {
        for j in 0..n {
            let at = i * n + j;
            let (re_error, im_error) = error.map_or((0.0, 0.0), |e| (e.re[at], e.im[at]));
            if i % 2 == j % 2 {
                let (block, block_error) = if i % 2 == 0 {
                    (&mut out.alpha, &mut out.alpha_error)
                } else {
                    (&mut out.beta, &mut out.beta_error)
                };
                block[(i / 2) * m + j / 2] = one.re[at];
                block_error[(i / 2) * m + j / 2] = re_error;
                out.dropped.max_imaginary = out.dropped.max_imaginary.max(one.im[at].abs());
                out.dropped.max_standard_error = out.dropped.max_standard_error.max(im_error);
            } else {
                let magnitude = one.re[at].hypot(one.im[at]);
                out.dropped.max_spin_mixing = out.dropped.max_spin_mixing.max(magnitude);
                out.dropped.max_standard_error =
                    out.dropped.max_standard_error.max(re_error).max(im_error);
            }
        }
    }
    if error.is_none() {
        refuse_dropped(out.dropped.max_imaginary, out.dropped.max_spin_mixing)?;
    }
    Ok(out)
}

fn refuse_dropped(max_imaginary: f64, max_spin_mixing: f64) -> Result<()> {
    if max_imaginary > EXACT_TOLERANCE || max_spin_mixing > EXACT_TOLERANCE {
        return Err(QError::Unsupported {
            what: format!(
                "a real, spin-blocked readout of a matrix with imaginary part {max_imaginary:e} \
                 and α–β block {max_spin_mixing:e}"
            ),
            hint: Some(
                "the classical layout holds real same-spin blocks only; a complex or \
                 spin-mixing state has no representation in it"
                    .into(),
            ),
        });
    }
    Ok(())
}

/// The spin-summed spatial two-particle matrix of an exact spin-orbital one.
///
/// An estimated spatial matrix is not built here: its error bars need the
/// covariance of the four spin components, so `rdm::ObservableSet` estimates
/// each spin-summed element as one observable instead.
///
/// # Errors
/// [`QError::InvalidInput`] for a malformed matrix; [`QError::Unsupported`]
/// when a spin-summed element has an imaginary part above
/// [`EXACT_TOLERANCE`].
pub fn spatial_two(two: &TwoRdm) -> Result<SpatialTwoRdm> {
    let n = two.spin_orbitals;
    if n == 0 || !n.is_multiple_of(2) || two.re.len() != n.pow(4) || two.im.len() != n.pow(4) {
        return Err(invalid(format!(
            "a two-particle matrix on {n} spin orbitals with {} entries is malformed",
            two.re.len()
        )));
    }
    let m = n / 2;
    let mut out = SpatialTwoRdm::zeros(m);
    let mut max_imaginary: f64 = 0.0;
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    let (mut re, mut im) = (0.0, 0.0);
                    for sigma in 0..2 {
                        for tau in 0..2 {
                            let value =
                                two.get(2 * p + sigma, 2 * q + sigma, 2 * r + tau, 2 * s + tau);
                            re += value.re;
                            im += value.im;
                        }
                    }
                    out.values[((p * m + q) * m + r) * m + s] = re;
                    max_imaginary = max_imaginary.max(im.abs());
                }
            }
        }
    }
    refuse_dropped(max_imaginary, 0.0)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_land_where_the_layout_says() {
        // Two spatial orbitals; D[i,j] = 10·i + j on the same-spin entries.
        let mut one = OneRdm::zeros(4);
        for i in 0..4 {
            for j in 0..4 {
                if i % 2 == j % 2 {
                    one.re[i * 4 + j] = (10 * i + j) as f64;
                }
            }
        }
        let out = spatial_one(&one, None).unwrap();
        // alpha[p·m + q] = D[2p, 2q]; beta[p·m + q] = D[2p+1, 2q+1].
        assert_eq!(out.alpha, vec![0.0, 2.0, 20.0, 22.0]);
        assert_eq!(out.beta, vec![11.0, 13.0, 31.0, 33.0]);
        assert!(out.alpha_error.iter().all(|e| *e == 0.0));
    }

    #[test]
    fn an_exact_matrix_that_does_not_fit_is_refused_and_an_estimate_reports() {
        let mut one = OneRdm::zeros(2);
        one.re[1] = 0.25; // D[α, β]
        one.re[2] = 0.25;
        assert!(matches!(
            spatial_one(&one, None),
            Err(QError::Unsupported { .. })
        ));
        let mut error = OneRdm::zeros(2);
        error.re[1] = 0.1;
        let out = spatial_one(&one, Some(&error)).unwrap();
        assert!((out.dropped.max_spin_mixing - 0.25).abs() < 1e-15);
        assert!((out.dropped.max_standard_error - 0.1).abs() < 1e-15);

        let mut complex = OneRdm::zeros(2);
        complex.im[0] = 1e-3;
        assert!(spatial_one(&complex, None).is_err());
        assert!(spatial_one(&OneRdm::zeros(3), None).is_err());
        assert!(spatial_one(&one, Some(&OneRdm::zeros(4))).is_err());
        assert!(spatial_two(&TwoRdm::zeros(3)).is_err());
    }
}
