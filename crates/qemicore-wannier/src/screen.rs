//! The screen of a general complex polarisation: `W − v` at a complex
//! frequency, from a dielectric matrix that is not Hermitian.
//!
//! [`crate::crpa`] factorises the Hermitian, positive definite
//! `ε̃ = 1 − v^{1/2} P v^{1/2}` of a static polarisation by Cholesky. At a
//! real frequency, or for states without time-reversal symmetry, `P(q, z)`
//! of [`crate::polarisation::response`] is a general complex matrix, and so
//! is `ε̃`: it is factorised here by Gaussian elimination with partial
//! pivoting, serially per mesh point, and a pivot below [`SINGULARITY`] of
//! the largest element is refused. The correction to an element is
//! `x_a† (ε̃⁻¹ − 1) x_b` with `x = v^{1/2} ρ̃`, assembled by
//! [`crate::interactions`] with the imaginary parts kept.
//!
//! # The `Q = 0` term
//!
//! Without a limit `q → 0` the `Q = 0` term stays the bare module's. With
//! one (the interband head and wings of [`crate::head::response`] and the
//! Drude limit of a metal) the head of `ε̃(q̂)` is `1 − 4π q̂·Π(z)·q̂`, its
//! column and row wings `C_G = −√4π v_G^{1/2} q̂·c_G` and
//! `R_G = −√4π v_G^{1/2} q̂·r_G`, and by block inversion
//!
//! ```text
//! [ε̃(q̂)⁻¹]₀₀ = 1/(q̂·ε(z)·q̂) ,
//! ε_ab(z) = δ_ab − 4πΠ_ab(z) − ½ (R_a^T B⁻¹ C_b + R_b^T B⁻¹ C_a) ,
//! body⁻¹ = B⁻¹ + B⁻¹ C(q̂) R(q̂)^T B⁻¹ /(q̂·ε·q̂) ,
//! ```
//!
//! `B` the body. The antisymmetric part of `ε` (a Hall response) drops out
//! of `q̂·ε·q̂`. For a metal `Π` holds the Drude term `Ω²/(4π A(z))` and
//! the wings the intraband term `d_G/z_D`, with `A = ω(ω + iη)` and
//! `z_D = ω + iη` on the real axis and `A = −ω²`, `z_D = iω` on the
//! imaginary one (see [`crate::spectral`] for why). The `Q = 0` term
//! becomes `ξ_ε(z)` and the body is averaged over directions with the
//! moments `⟨q̂_a q̂_b/(q̂·ε·q̂)⟩`, where
//!
//! - **a real positive definite tensor** (the imaginary axis, and `ω = 0` on
//!   the real axis for time-reversal-symmetric states) gives `ξ_ε` and the
//!   moments exactly as [`crate::crpa`] does;
//! - **an isotropic complex tensor** `ε = ε̄·1` gives `ξ_ε = ξ/ε̄` and the
//!   moments `δ_ab/(3ε̄)` — the analytic continuation of the real isotropic
//!   case;
//! - **a metal at `ω = 0`**, whose Drude term diverges in every direction
//!   when `Ω²` is positive definite, gives `ξ_ε = 0` (the `Q = 0` term is
//!   screened completely) and the static limit of the body: at `ω = 0` the
//!   response carries its static Fermi-surface term on either axis (see
//!   [`crate::polarisation`]), its head `P_00` tends to `−D`, and the body
//!   is the Schur complement `P_GG' − P_G0 P_0G'/P_00` — the Thomas–Fermi
//!   limit of [`crate::crpa`], which needs `−P_00` to agree with the Drude
//!   density of states to [`crate::crpa::SURFACE_AGREEMENT`];
//! - anything else — an anisotropic complex tensor, or a metal at `ω = 0`
//!   that conducts in fewer than three directions — is refused by name: no
//!   exact `ξ_ε` is computed for it.

use qemicore_common::{Result, ctx::Ctx, units::Length};
use qemicore_pbc::Lattice;
use qemicore_tensor::complex::Complex;
use rayon::prelude::*;

use crate::{
    bloch::{Bloch, mesh_coordinates},
    crpa::{
        PIVOT_TOLERANCE, SURFACE_AGREEMENT, principal, roots, screened_madelung, sphere_average,
        supercell_indices,
    },
    head::{Drude, ResponseLimit},
    interactions::{Correction, madelung},
    linear::{invalid, numeric, unsupported},
    polarisation::{Axis, MAX_PLANE_WAVES, Polarisation, QPoint},
};

/// Smallest modulus of a pivot of `ε̃`, relative to its largest element,
/// accepted before the dielectric matrix is refused as singular.
pub const SINGULARITY: f64 = 1e-12;

/// Largest `|Im ε_ab|`, relative to the largest `|ε_ab|`, below which the
/// macroscopic tensor is treated as real (its imaginary part is the
/// eigensolver's departure from time-reversal symmetry).
pub const REALITY: f64 = 1e-8;

/// Largest `|ε_ab − ε̄ δ_ab|`, relative to `|ε̄|`, below which a complex
/// macroscopic tensor is treated as isotropic.
pub const ISOTROPY: f64 = 1e-8;

/// Smallest eigenvalue of the squared plasma frequency tensor, relative to
/// its largest, for a metal to conduct in every direction.
pub const CONDUCTING: f64 = 1e-8;

/// `1/z`.
fn reciprocal(z: Complex) -> Complex {
    z.conj().scale(1.0 / z.norm_sqr())
}

/// `Σ a_i* b_i`.
fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += x.conj() * *y;
    }
    total
}

/// `Σ a_i b_i`, without conjugation.
fn product(a: &[Complex], b: &[Complex]) -> Complex {
    let mut total = Complex::ZERO;
    for (x, y) in a.iter().zip(b) {
        total += *x * *y;
    }
    total
}

/// `P A = L U` of a square complex matrix, row-major, `L` with a unit
/// diagonal below and `U` on and above it.
pub(crate) struct Lu {
    size: usize,
    values: Vec<Complex>,
    pivots: Vec<usize>,
    /// Smallest modulus of a pivot.
    pub(crate) smallest: f64,
}

impl Lu {
    /// Factorise the row-major `values` of a `size × size` matrix; refuses a
    /// pivot below [`SINGULARITY`] of the largest element.
    pub(crate) fn new(ctx: &Ctx, size: usize, mut values: Vec<Complex>) -> Result<Self> {
        let largest = values.iter().fold(0.0_f64, |a, z| a.max(z.abs()));
        if !largest.is_finite() {
            return Err(invalid(
                "wannier.polarisation",
                "the dielectric matrix holds nonfinite values",
            ));
        }
        let mut pivots = Vec::with_capacity(size);
        let mut smallest = f64::INFINITY;
        for column in 0..size {
            ctx.check_cancelled()?;
            // The first row of largest modulus: a fixed choice.
            let mut chosen = column;
            for row in column + 1..size {
                if values[row * size + column].abs() > values[chosen * size + column].abs() {
                    chosen = row;
                }
            }
            if chosen != column {
                for j in 0..size {
                    values.swap(column * size + j, chosen * size + j);
                }
            }
            pivots.push(chosen);
            let pivot = values[column * size + column];
            let modulus = pivot.abs();
            if modulus.is_nan() || modulus < SINGULARITY * largest {
                return Err(numeric(
                    "qemicore_wannier::screen",
                    format!(
                        "the dielectric matrix is singular to {SINGULARITY:e} of its largest element at plane wave {column} (pivot {modulus:e}): the screened interaction is not defined at this frequency"
                    ),
                ));
            }
            smallest = smallest.min(modulus);
            let inverse = reciprocal(pivot);
            for row in column + 1..size {
                let factor = values[row * size + column] * inverse;
                values[row * size + column] = factor;
                if factor.re != 0.0 || factor.im != 0.0 {
                    for j in column + 1..size {
                        let update = factor * values[column * size + j];
                        values[row * size + j] = values[row * size + j] - update;
                    }
                }
            }
        }
        Ok(Self {
            size,
            values,
            pivots,
            smallest,
        })
    }

    /// Solve `A x = b` in place.
    #[allow(clippy::needless_range_loop)] // Triangular solves index two arrays by one row.
    pub(crate) fn solve(&self, x: &mut [Complex]) {
        let n = self.size;
        for (column, &pivot) in self.pivots.iter().enumerate() {
            x.swap(column, pivot);
        }
        for row in 0..n {
            let mut total = x[row];
            for j in 0..row {
                total = total - self.values[row * n + j] * x[j];
            }
            x[row] = total;
        }
        for row in (0..n).rev() {
            let mut total = x[row];
            for j in row + 1..n {
                total = total - self.values[row * n + j] * x[j];
            }
            x[row] = total * reciprocal(self.values[row * n + row]);
        }
    }

    /// Solve `Aᵀ y = r` in place (no conjugation).
    #[allow(clippy::needless_range_loop)] // Triangular solves index two arrays by one row.
    pub(crate) fn solve_transposed(&self, y: &mut [Complex]) {
        let n = self.size;
        // Uᵀ z = r: forward.
        for row in 0..n {
            let mut total = y[row];
            for j in 0..row {
                total = total - self.values[j * n + row] * y[j];
            }
            y[row] = total * reciprocal(self.values[row * n + row]);
        }
        // Lᵀ w = z: backward, unit diagonal.
        for row in (0..n).rev() {
            let mut total = y[row];
            for j in row + 1..n {
                total = total - self.values[j * n + row] * y[j];
            }
            y[row] = total;
        }
        for (column, &pivot) in self.pivots.iter().enumerate().rev() {
            y.swap(column, pivot);
        }
    }
}

/// How the `Q = 0` term of a complex screen was treated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Treatment {
    /// Left bare: no limit `q → 0` was supplied.
    Bare,
    /// A real positive definite macroscopic tensor: `ξ_ε` and the moments of
    /// the static module, exactly.
    RealTensor,
    /// An isotropic complex tensor `ε̄`: `ξ/ε̄` and `δ_ab/(3ε̄)`; the largest
    /// relative departure from isotropy, below [`ISOTROPY`], is given.
    Isotropic {
        /// `max |ε_ab − ε̄ δ_ab| / |ε̄|`.
        anisotropy: f64,
    },
    /// A metal at `ω = 0` with a positive definite plasma tensor: the
    /// `Q = 0` term screened completely, `ξ_ε = 0`.
    ScreenedCompletely,
}

/// The limit `q → 0` that screened the `Q = 0` term of a complex screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dielectric {
    /// `ε(z)` with local fields, Cartesian, complex symmetric; `None` when
    /// the `Q = 0` term was screened completely or left bare.
    pub tensor: Option<[[Complex; 3]; 3]>,
    /// `1 − 4πΠ(z)`, the Drude term included; `None` likewise.
    pub without_local_fields: Option<[[Complex; 3]; 3]>,
    /// `ξ_ε(z)` in Hartree: the Madelung constant of the screened kernel.
    pub madelung: Complex,
    /// `ξ_ε(z) − ξ` in Hartree: what the screening of the `Q = 0` term added
    /// to every density–density element (times the two charges).
    pub shift: Complex,
    /// How `ξ_ε` was obtained.
    pub treatment: Treatment,
}

/// What screens the `Q = 0` term.
pub(crate) enum Zero<'a> {
    /// Nothing: the bare module's term.
    Bare,
    /// The limit `q → 0` at the screen's frequency, with the Drude limit.
    Limit {
        limit: &'a ResponseLimit,
        drude: &'a Drude,
    },
}

/// One mesh point of a complex screen.
struct Factor {
    coordinates: [usize; 3],
    indices: Vec<usize>,
    roots: Vec<f64>,
    lu: Lu,
    /// At `q = 0` with a limit: `u_b = B⁻¹ C_b` and `t_a = B⁻ᵀ R_a`.
    wings: Option<([Vec<Complex>; 3], [Vec<Complex>; 3])>,
}

/// The screening part `W − v` of a general complex polarisation.
pub(crate) struct ComplexScreen {
    mesh: [usize; 3],
    volume: f64,
    factors: Vec<Factor>,
    moments: [[Complex; 3]; 3],
    /// The treatment of the `Q = 0` term.
    pub(crate) dielectric: Dielectric,
}

/// Refuse a malformed, nonfinite or oversized mesh point.
fn check_point(point: &QPoint) -> Result<()> {
    let size = point.vectors.len();
    if point.squares.len() != size || point.matrix.rows() != size || point.matrix.cols() != size {
        return Err(invalid(
            "wannier.polarisation",
            "a mesh point of the polarisation needs one length and one row and column per plane wave",
        ));
    }
    if size > MAX_PLANE_WAVES {
        return Err(unsupported(
            format!("a dielectric matrix of {size} plane waves"),
            "the dense factorisation is limited to 2048 plane waves per mesh point; lower the dielectric cutoff",
        ));
    }
    let finite = point
        .matrix
        .as_slice()
        .iter()
        .all(|z| z.re.is_finite() && z.im.is_finite())
        && point.squares.iter().all(|square| square.is_finite());
    if !finite {
        return Err(invalid(
            "wannier.polarisation",
            "the polarisation holds nonfinite values",
        ));
    }
    Ok(())
}

/// The Madelung constant `ξ` of the Born–von Kármán supercell of `bloch`,
/// in Hartree.
pub(crate) fn supercell_madelung(ctx: &Ctx, bloch: &Bloch) -> Result<f64> {
    let mesh = bloch.mesh();
    let direct = bloch.cell().direct();
    let lattice = Lattice::new(std::array::from_fn(|i| {
        std::array::from_fn(|axis| Length::bohr(direct[i][axis] * mesh[i] as f64))
    }))?;
    madelung(ctx, &lattice)
}

/// The row-major `ε̃ = 1 − v^{1/2} P v^{1/2}` of one mesh point; with
/// `schur`, of the point `q = 0` of a metal at `ω = 0`, with
/// `P_GG' − P_G0 P_0G'/P_00` in place of the body (see the module docs).
fn dielectric(point: &QPoint, roots: &[f64], schur: bool) -> Vec<Complex> {
    let size = roots.len();
    let head = point.matrix.get(0, 0);
    let inverse_head = if schur {
        reciprocal(head)
    } else {
        Complex::ZERO
    };
    let mut values = vec![Complex::ZERO; size * size];
    for row in 0..size {
        for column in 0..size {
            let mut entry = point.matrix.get(row, column);
            if schur && row > 0 && column > 0 {
                entry =
                    entry - point.matrix.get(row, 0) * point.matrix.get(0, column) * inverse_head;
            }
            let screened = entry.scale(roots[row] * roots[column]);
            values[row * size + column] = if row == column {
                Complex::ONE - screened
            } else {
                Complex::ZERO - screened
            };
        }
    }
    values
}

/// `A(z)` of the Drude term `Ω²/(4π A)` and `1/z_D` of the intraband wings
/// (see the module docs); `None` for `A = 0` (`ω = 0`).
fn drude_factors(axis: Axis, omega: f64) -> Option<(Complex, Complex)> {
    if omega == 0.0 {
        return None;
    }
    Some(match axis {
        Axis::Real { broadening } => (
            Complex::new(omega * omega, omega * broadening),
            reciprocal(Complex::new(omega, broadening)),
        ),
        Axis::Imaginary => (
            Complex::real(-omega * omega),
            reciprocal(Complex::new(0.0, omega)),
        ),
    })
}

impl ComplexScreen {
    /// The screen of `polarisation` (general complex matrices on the mesh of
    /// `bloch`) with its `Q = 0` term treated by `zero`; `bare` is the
    /// Madelung constant `ξ` of the supercell ([`supercell_madelung`]).
    #[allow(clippy::too_many_lines)] // Every mesh point, then the limit at q = 0.
    #[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
    pub(crate) fn new(
        ctx: &Ctx,
        bloch: &Bloch,
        polarisation: &Polarisation,
        zero: &Zero<'_>,
        bare: f64,
    ) -> Result<Self> {
        let mesh = bloch.mesh();
        if polarisation.mesh != mesh || polarisation.points.len() != bloch.kpoints() {
            return Err(invalid(
                "wannier.polarisation",
                "the polarisation was computed on another mesh than the Bloch set",
            ));
        }
        let mut bytes: u64 = 0;
        for point in &polarisation.points {
            let size = point.vectors.len() as u64;
            bytes = bytes.saturating_add(size * size * 16 + size * 40);
        }
        ctx.memory().check(bytes)?;
        let mut factors = polarisation
            .points
            .par_iter()
            .enumerate()
            .map(|(q, point)| {
                ctx.check_cancelled()?;
                check_point(point)?;
                let indices = supercell_indices(bloch, point, q)?;
                let roots = roots(point);
                let size = roots.len();
                let values = dielectric(point, &roots, false);
                Ok(Factor {
                    coordinates: mesh_coordinates(mesh, q),
                    indices,
                    roots,
                    lu: Lu::new(ctx, size, values)?,
                    wings: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut moments = [[Complex::ZERO; 3]; 3];
        let dielectric = match zero {
            Zero::Bare => Dielectric {
                tensor: None,
                without_local_fields: None,
                madelung: Complex::real(bare),
                shift: Complex::ZERO,
                treatment: Treatment::Bare,
            },
            Zero::Limit { limit, drude } => {
                let basis = &limit.limit;
                let (Some(point), Some(factor)) =
                    (polarisation.points.first(), factors.first_mut())
                else {
                    return Err(invalid(
                        "wannier.polarisation",
                        "the polarisation holds no mesh point",
                    ));
                };
                let size = factor.roots.len();
                let matches = basis.mesh == polarisation.mesh
                    && basis.bands == polarisation.bands
                    && basis.cutoff.to_bits() == polarisation.cutoff.to_bits()
                    && basis.target == polarisation.target
                    && basis.vectors == point.vectors
                    && limit.column.len() == size
                    && limit.row.len() == size
                    && drude.intraband.len() == size
                    && point.squares.first().is_some_and(|&square| square == 0.0);
                if !matches {
                    return Err(invalid(
                        "wannier.head",
                        "the limit q → 0 was computed for other bands, cutoff, target, mesh or basis than the polarisation",
                    ));
                }
                let metal = drude.states > 0;
                let factors_of = drude_factors(limit.axis, limit.frequency);
                if metal && factors_of.is_none() {
                    // ω = 0: the Drude head diverges in every direction in
                    // which the metal conducts.
                    let largest = drude.principal[2];
                    if drude.principal[0].is_nan() || drude.principal[0] <= CONDUCTING * largest {
                        return Err(unsupported(
                            format!(
                                "the limit q → 0 at ω = 0 of a metal that conducts in fewer than three directions (squared plasma frequencies {:?} Ha²)",
                                drude.principal
                            ),
                            "the Drude head diverges only along the directions in which the metal conducts, and the Madelung constant of that partly screened kernel is not computed; ask for ω > 0 on the imaginary axis, or leave the Q = 0 term bare",
                        ));
                    }
                    // The static limit: the q = 0 body is the Schur
                    // complement of P_00, which carries the static
                    // Fermi-surface term at ω = 0 on either axis.
                    let density = -point.matrix.get(0, 0);
                    let expected = drude.density_of_states;
                    if !(density.re > 0.0
                        && (density - Complex::real(expected)).abs()
                            <= SURFACE_AGREEMENT * expected)
                    {
                        return Err(invalid(
                            "wannier.polarisation",
                            format!(
                                "the response at q = 0 holds −P_00 = {density:?} Hartree⁻¹ Bohr⁻³ against the Drude density of states {expected:e}: it does not carry the static Fermi-surface term a metal's response at ω = 0 must carry"
                            ),
                        ));
                    }
                    factor.lu = Lu::new(ctx, size, dielectric(point, &factor.roots, true))?;
                    Dielectric {
                        tensor: None,
                        without_local_fields: None,
                        madelung: Complex::ZERO,
                        shift: Complex::real(-bare),
                        treatment: Treatment::ScreenedCompletely,
                    }
                } else {
                    let root = (4.0 * std::f64::consts::PI).sqrt();
                    let intraband = factors_of.map_or(Complex::ZERO, |(_, wing)| wing);
                    let mut columns: [Vec<Complex>; 3] = std::array::from_fn(|b| {
                        (0..size)
                            .map(|g| {
                                if g == 0 {
                                    Complex::ZERO
                                } else {
                                    (limit.column[g][b] + drude.intraband[g][b] * intraband)
                                        .scale(-root * factor.roots[g])
                                }
                            })
                            .collect()
                    });
                    let rows: [Vec<Complex>; 3] = std::array::from_fn(|a| {
                        (0..size)
                            .map(|g| {
                                if g == 0 {
                                    Complex::ZERO
                                } else {
                                    (limit.row[g][a] + drude.intraband[g][a].conj() * intraband)
                                        .scale(-root * factor.roots[g])
                                }
                            })
                            .collect()
                    });
                    let mut transposed = rows.clone();
                    for column in &mut columns {
                        factor.lu.solve(column);
                    }
                    for row in &mut transposed {
                        factor.lu.solve_transposed(row);
                    }
                    let four_pi = 4.0 * std::f64::consts::PI;
                    let mut without = [[Complex::ZERO; 3]; 3];
                    let mut tensor = [[Complex::ZERO; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            let mut head = limit.head[a][b];
                            if let Some((denominator, _)) = factors_of {
                                head += reciprocal(denominator).scale(drude.plasma[a][b] / four_pi);
                            }
                            let unit = Complex::real(f64::from(u8::from(a == b)));
                            without[a][b] = unit - head.scale(four_pi);
                            let local = (product(&rows[a], &columns[b])
                                + product(&rows[b], &columns[a]))
                            .scale(0.5);
                            tensor[a][b] = without[a][b] - local;
                        }
                    }
                    let largest = tensor.iter().flatten().fold(0.0_f64, |m, z| m.max(z.abs()));
                    let largest_imaginary = tensor
                        .iter()
                        .flatten()
                        .fold(0.0_f64, |m, z| m.max(z.im.abs()));
                    let real: [[f64; 3]; 3] =
                        std::array::from_fn(|a| std::array::from_fn(|b| tensor[a][b].re));
                    let real_definite = largest_imaginary <= REALITY * largest && {
                        let (values, _) = principal(ctx, &real)?;
                        values.iter().all(|value| *value >= 1.0 - PIVOT_TOLERANCE)
                    };
                    let mean = (tensor[0][0] + tensor[1][1] + tensor[2][2]).scale(1.0 / 3.0);
                    let mut anisotropy: f64 = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            let expected = if a == b { mean } else { Complex::ZERO };
                            anisotropy = anisotropy.max((tensor[a][b] - expected).abs());
                        }
                    }
                    let anisotropy = anisotropy / mean.abs();
                    let (madelung, treatment) = if real_definite {
                        let (_, screened) = screened_madelung(ctx, bloch, &real)?;
                        let (_, real_moments) = sphere_average(ctx, &real)?;
                        for a in 0..3 {
                            for b in 0..3 {
                                moments[a][b] = Complex::real(real_moments[a][b]);
                            }
                        }
                        (Complex::real(screened), Treatment::RealTensor)
                    } else if anisotropy <= ISOTROPY && mean.abs() > 0.0 {
                        let inverse = reciprocal(mean);
                        for a in 0..3 {
                            moments[a][a] = inverse.scale(1.0 / 3.0);
                        }
                        (inverse.scale(bare), Treatment::Isotropic { anisotropy })
                    } else {
                        return Err(unsupported(
                            format!(
                                "the Q = 0 term screened by an anisotropic complex macroscopic tensor (relative anisotropy {anisotropy:e}) at {:?} ω = {} Ha",
                                limit.axis, limit.frequency
                            ),
                            "the Madelung constant of the kernel 4π/(q·ε·q) is computed for a real positive definite tensor and, by continuation, for an isotropic complex one only; leave the Q = 0 term bare, or ask on the imaginary axis",
                        ));
                    };
                    factor.wings = Some((columns, transposed));
                    Dielectric {
                        tensor: Some(tensor),
                        without_local_fields: Some(without),
                        madelung,
                        shift: madelung - Complex::real(bare),
                        treatment,
                    }
                }
            }
        };
        Ok(Self {
            mesh,
            volume: bloch.cell().volume() * bloch.kpoints() as f64,
            factors,
            moments,
            dielectric,
        })
    }

    /// Dimension of the largest dielectric matrix.
    pub(crate) fn largest(&self) -> usize {
        self.factors
            .iter()
            .map(|factor| factor.roots.len())
            .max()
            .unwrap_or(0)
    }

    /// Smallest modulus of a pivot of any `ε̃(q)`.
    pub(crate) fn smallest_pivot(&self) -> f64 {
        self.factors
            .iter()
            .map(|factor| factor.lu.smallest)
            .fold(f64::INFINITY, f64::min)
    }
}

impl Correction for ComplexScreen {
    #[allow(clippy::needless_range_loop)] // Cartesian tensors are indexed by component.
    fn energy(&self, a: &[Complex], b: &[Complex], shift: [i32; 3]) -> Complex {
        let mut total = Complex::ZERO;
        let moved = shift != [0, 0, 0];
        for factor in &self.factors {
            let gather = |density: &[Complex]| -> Vec<Complex> {
                factor
                    .indices
                    .iter()
                    .zip(&factor.roots)
                    .map(|(&index, &root)| density[index].scale(root))
                    .collect()
            };
            let (left, right) = (gather(a), gather(b));
            let bare = inner(&left, &right);
            let mut solved = right.clone();
            factor.lu.solve(&mut solved);
            let mut term = inner(&left, &solved) - bare;
            if let Some((columns, rows)) = &factor.wings {
                // The body of the inverse at q → 0, averaged over directions:
                // Σ_ab ⟨q̂_a q̂_b/(q̂·ε·q̂)⟩ (x_a† B⁻¹ C_b)(R_a^T B⁻¹ x_b).
                let from_left: [Complex; 3] = std::array::from_fn(|c| inner(&left, &columns[c]));
                let to_right: [Complex; 3] = std::array::from_fn(|c| product(&rows[c], &right));
                for i in 0..3 {
                    for j in 0..3 {
                        term += self.moments[i][j] * to_right[i] * from_left[j];
                    }
                }
            }
            if moved {
                // exp(−i q·R) with q·R = 2π Σ m_i R_i / N_i, as in the bare kernel.
                let mut fraction = 0.0;
                for ((&divisions, &coordinate), &step) in
                    self.mesh.iter().zip(&factor.coordinates).zip(&shift)
                {
                    let size = i64::try_from(divisions).unwrap_or(1);
                    let product =
                        (i64::try_from(coordinate).unwrap_or(0) * i64::from(step)).rem_euclid(size);
                    fraction += product as f64 / size as f64;
                }
                let angle = std::f64::consts::TAU * fraction;
                term = term * Complex::new(angle.cos(), -angle.sin());
            }
            total += term;
        }
        total.scale(1.0 / self.volume) + a[0].conj() * b[0] * self.dielectric.shift
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `A x = b` and `Aᵀ y = r` for a fixed non-Hermitian matrix against
    /// multiplication back.
    #[test]
    #[allow(clippy::needless_range_loop)] // A matrix product written out.
    fn the_factorisation_solves_a_general_complex_system_and_its_transpose() {
        let ctx = Ctx::new();
        let n = 5;
        let entry = |i: usize, j: usize| {
            let (x, y) = (i as f64, j as f64);
            Complex::new(
                (0.3 * x + 0.7 * y).sin() + if i == j { 2.0 } else { 0.0 },
                (0.5 * x * y + 0.2).cos() - 0.4,
            )
        };
        let values: Vec<Complex> = (0..n * n).map(|k| entry(k / n, k % n)).collect();
        let lu = Lu::new(&ctx, n, values).unwrap();
        let b: Vec<Complex> = (0..n)
            .map(|i| Complex::new(i as f64 - 1.5, 0.25 * i as f64))
            .collect();
        let mut x = b.clone();
        lu.solve(&mut x);
        let mut y = b.clone();
        lu.solve_transposed(&mut y);
        for i in 0..n {
            let mut ax = Complex::ZERO;
            let mut aty = Complex::ZERO;
            for j in 0..n {
                ax += entry(i, j) * x[j];
                aty += entry(j, i) * y[j];
            }
            assert!((ax - b[i]).abs() < 1e-13, "{i}");
            assert!((aty - b[i]).abs() < 1e-13, "{i}");
        }
        // A singular matrix is refused.
        let singular = vec![Complex::ONE; 4];
        assert!(Lu::new(&ctx, 2, singular).is_err());
    }
}
