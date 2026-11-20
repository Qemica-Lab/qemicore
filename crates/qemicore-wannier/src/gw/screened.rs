//! The correlation part of the screened interaction, `W^c = W − v`, on the
//! mesh at imaginary frequencies, contracted with the pair densities.
//!
//! # Away from `q = 0`
//!
//! `W^c_{GG'}(q, iν) = v_G^{1/2} [ε̃⁻¹(q, iν) − 1]_{GG'} v_{G'}^{1/2}` with
//! `ε̃ = 1 − v^{1/2} P v^{1/2}` the symmetrised dielectric matrix of the even
//! part of [`crate::polarisation::imaginary`], inverted by
//! [`crate::crpa::inverse_dielectric`] (Cholesky; pivots at least one, so
//! `W^c` is negative semidefinite). Inside the dielectric cutoff only: beyond
//! it nothing screens.
//!
//! # At `q = 0`
//!
//! With the head and wings of [`crate::head::imaginary`] at the same `iν`,
//! the macroscopic tensor `ε(iν)` with local fields of
//! [`crate::crpa::macroscopic_dielectric`], and the body `B` of `ε̃`:
//!
//! - **the head** `(4π/q²)([ε̃⁻¹]₀₀ − 1) = 4π/(q·ε·q) − 4π/q²` is integrable
//!   and enters as the Madelung constant of the screened kernel minus that
//!   of the bare one, `ξ_ε − ξ`, times `|x₀|² = δ_{mn}` — the convention of
//!   [`crate::crpa`] (*The `Q = 0` term*). For an isotropic tensor
//!   (to [`crate::screen::ISOTROPY`]) `ξ_ε = ξ/ε̄` exactly; otherwise the
//!   Ewald sum of the mapped lattice;
//! - **the body** `B⁻¹ + B⁻¹ C(q̂) C(q̂)† B⁻¹/(q̂·ε·q̂)`, which depends on the
//!   direction of approach, averaged over the unit sphere with the moments
//!   `⟨q̂_a q̂_b/(q̂·ε·q̂)⟩` of [`crate::crpa`];
//! - **the wings** `W_{G0} ∝ 1/q` are odd in `q̂`. Against `x₀ = δ_{mn}` they
//!   average to zero. Against `x₀ = q·v_{mn}/Δ` of two different bands (k·p)
//!   they leave a finite, direction-dependent term of the `q = 0` cell, as
//!   does the head against `|x₀|²`; both are **left out** (their share of
//!   the q sum falls as `1/N_k`) and named on every result.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    bloch::Bloch,
    crpa::{inverse_dielectric, macroscopic_dielectric, roots, screened_madelung, sphere_average},
    frequency::ODD_TOLERANCE,
    head::{self, ImaginaryLimit, Limit, Velocities},
    linear::unsupported,
    polarisation::{self, Imaginary, MAX_FREQUENCIES, Polarisation},
    screen::ISOTROPY,
};

/// The polarisation and its limit `q → 0` at every frequency.
pub(crate) struct Screen {
    pub(crate) polarisations: Vec<Imaginary>,
    pub(crate) limits: Vec<ImaginaryLimit>,
    /// Largest measured relative odd part, of the polarisation or its wings.
    pub(crate) odd: f64,
}

/// [`polarisation::imaginary`] and [`head::imaginary`] at `frequencies`, in
/// passes of at most [`MAX_FREQUENCIES`].
///
/// # Errors
/// As those two; refuses a set whose odd part exceeds [`ODD_TOLERANCE`].
pub(crate) fn screen(
    ctx: &Ctx,
    bloch: &Bloch,
    controls: &polarisation::Controls,
    frequencies: &[f64],
) -> Result<Screen> {
    let mut polarisations = Vec::with_capacity(frequencies.len());
    let mut limits = Vec::with_capacity(frequencies.len());
    for chunk in frequencies.chunks(MAX_FREQUENCIES) {
        limits.extend(head::imaginary(
            ctx,
            bloch,
            controls,
            Velocities::Pseudopotential,
            chunk,
            None,
        )?);
        polarisations.extend(polarisation::imaginary(ctx, bloch, controls, chunk)?);
    }
    let odd = polarisations
        .iter()
        .map(|p| p.odd)
        .chain(limits.iter().map(|l| l.odd))
        .fold(0.0, f64::max);
    if odd.is_nan() || odd > ODD_TOLERANCE {
        return Err(unsupported(
            format!(
                "G0W0 with states that lack time-reversal symmetry: the odd part of the polarisation is {odd:e} of its halves"
            ),
            "the imaginary-axis screen uses the even part only; converge the states more tightly, or take a band count that does not cut a degenerate multiplet",
        ));
    }
    Ok(Screen {
        polarisations,
        limits,
        odd,
    })
}

impl Screen {
    /// The same screen at the lower dielectric cutoff `cutoff`: the leading
    /// blocks, identical to a computation at that cutoff.
    pub(crate) fn truncated(&self, cutoff: f64) -> Result<Self> {
        let polarisations = self
            .polarisations
            .iter()
            .map(|p| {
                Ok(Imaginary {
                    frequency: p.frequency,
                    polarisation: p.polarisation.truncated(cutoff)?,
                    odd: p.odd,
                })
            })
            .collect::<Result<_>>()?;
        let limits = self
            .limits
            .iter()
            .map(|l| {
                Ok(ImaginaryLimit {
                    frequency: l.frequency,
                    limit: l.limit.truncated(cutoff)?,
                    odd: l.odd,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            polarisations,
            limits,
            odd: self.odd,
        })
    }
}

/// `W^c` at one frequency on every mesh point.
pub(crate) struct Correlation {
    /// `(size, values)` per mesh point, row-major, Hartree Bohr³; zero in the
    /// `Q = 0` row and column.
    pub(crate) matrices: Vec<(usize, Vec<Complex>)>,
    /// `ξ_ε − ξ`, Hartree: the head of `W^c` at `q = 0`.
    pub(crate) head: f64,
}

/// `W^c` of `polarisation` on its mesh with the limit `limit` at `q = 0`;
/// `madelung` is `ξ` of the supercell.
///
/// # Errors
/// As [`inverse_dielectric`] and [`macroscopic_dielectric`]; propagates the
/// Ewald sum of an anisotropic screened kernel.
#[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
pub(crate) fn correlation(
    ctx: &Ctx,
    bloch: &Bloch,
    polarisation: &Polarisation,
    limit: &Limit,
    madelung: f64,
) -> Result<Correlation> {
    let zero = &polarisation.points[0];
    let tensor = macroscopic_dielectric(ctx, zero, limit)?.tensor;
    let (_, moments) = sphere_average(ctx, &tensor)?;
    let mean = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
    let mut anisotropy: f64 = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let target = if a == b { mean } else { 0.0 };
            anisotropy = anisotropy.max((tensor[a][b] - target).abs() / mean);
        }
    }
    let screened = if anisotropy < ISOTROPY {
        madelung / mean
    } else {
        screened_madelung(ctx, bloch, &tensor)?.1
    };
    let matrices = polarisation
        .points
        .par_iter()
        .enumerate()
        .map(|(q, point)| {
            ctx.check_cancelled()?;
            let inverse = inverse_dielectric(ctx, point)?;
            let root = roots(point);
            let size = root.len();
            let mut body: Vec<Complex> = (0..size * size)
                .map(|index| inverse.get(index / size, index % size))
                .collect();
            if q == 0 {
                // y_a = ε̃⁻¹ U_a with U_a(G) = −√4π v_G^{1/2} b_G,a.
                let four_pi_root = (4.0 * std::f64::consts::PI).sqrt();
                let wings: [Vec<Complex>; 3] = std::array::from_fn(|a| {
                    (0..size)
                        .map(|g| {
                            if g == 0 {
                                Complex::ZERO
                            } else {
                                limit.wings[g][a].scale(-root[g] * four_pi_root)
                            }
                        })
                        .collect()
                });
                let images: [Vec<Complex>; 3] = std::array::from_fn(|a| {
                    (0..size)
                        .map(|row| {
                            let mut total = Complex::ZERO;
                            for column in 0..size {
                                total += body[row * size + column] * wings[a][column];
                            }
                            total
                        })
                        .collect()
                });
                for row in 0..size {
                    for column in 0..size {
                        let mut correction = Complex::ZERO;
                        for a in 0..3 {
                            for b in 0..3 {
                                correction += (images[a][row] * images[b][column].conj())
                                    .scale(moments[a][b]);
                            }
                        }
                        body[row * size + column] += correction;
                    }
                }
            }
            for row in 0..size {
                for column in 0..size {
                    let mut value = body[row * size + column];
                    if row == column {
                        value = value - Complex::ONE;
                    }
                    body[row * size + column] = value.scale(root[row] * root[column]);
                }
            }
            Ok((size, body))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Correlation {
        matrices,
        head: screened - madelung,
    })
}

/// `(1/Ω_sc) x† W^c(q) x`, plus the head `(ξ_ε − ξ)|x₀|²` at `q = 0`, in
/// Hartree; `x` may be longer than the matrix (a higher cutoff), and its
/// leading part is used.
pub(crate) fn contract(
    correlation: &Correlation,
    q: usize,
    x: &[Complex],
    supercell_volume: f64,
) -> f64 {
    let (size, values) = &correlation.matrices[q];
    let size = *size;
    let mut total = 0.0;
    for row in 0..size {
        let mut image = Complex::ZERO;
        for column in 0..size {
            image += values[row * size + column] * x[column];
        }
        total += (x[row].conj() * image).re;
    }
    let mut out = total / supercell_volume;
    if q == 0
        && let Some(first) = x.first()
    {
        out += correlation.head * first.norm_sqr();
    }
    out
}
