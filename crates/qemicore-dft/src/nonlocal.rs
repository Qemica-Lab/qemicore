//! VV10 nonlocal correlation.
//!
//! A correlation functional of the electron density alone that carries the
//! dispersion interaction, by a double integral over space:
//!
//! ```text
//! E_c^VV10 = ∫ n(r) [ β + ½ ∫ n(r′) Φ(r, r′) dr′ ] dr                    (Eq. 13)
//! Φ = −3 / [2 g g′ (g + g′)]                                             (Eq. 2)
//! g = ω₀(r) R² + κ(r),   g′ = ω₀(r′) R² + κ(r′),   R = |r − r′|          (Eqs. 3, 4)
//! ω₀ = √(ω_g² + ω_p²/3),   ω_p² = 4π n,   ω_g² = C |∇n/n|⁴               (Eqs. 5, 6)
//! κ = b (3π/2) [n/(9π)]^{1/6}                                            (Eq. 14)
//! β = (1/32) (3/b²)^{3/4}                                                (Eq. 11)
//! ```
//!
//! in Hartree atomic units. At large separation `Φ → −3/[2 ω₀ ω₀′ (ω₀ + ω₀′) R⁶]`
//! (Eq. 7), so two distant fragments attract as `−C₆/R⁶`; at `R → 0` the kernel
//! is finite, so the double sum needs no special treatment of coincident
//! points; and `β` is the constant that makes the whole functional vanish for
//! a uniform density.
//!
//! # Source
//!
//! O. A. Vydrov and T. Van Voorhis, J. Chem. Phys. 133, 244103 (2010), read as
//! arXiv:1009.1421v2 (23 December 2010) on 2026-10-14. Every formula here
//! carries the equation number it was typed from; the equation numbers above
//! and below are that document's. The asymptotic coefficient ([`c6`]) is
//! Eq. (14) of O. A. Vydrov and T. Van Voorhis, Phys. Rev. A 81, 062708
//! (2010), read as arXiv:1004.4850v2 the same day, whose Tables II and III
//! the tests compare with. Nothing was taken from another implementation.
//!
//! The functional has two parameters and this module has no defaults for
//! them: `b` (short-range damping) is fitted per parent functional and `C`
//! (the local gap, which sets `C₆`) per kind of density. The paper's own
//! functional uses `b = 5.9`, `C = 0.0093`; a functional that adopts VV10
//! states its pair ([`Parameters::new`]).
//!
//! # The potential
//!
//! Self-consistency needs `δE/δn`, which for a functional of `n` and
//! `γ = |∇n|²` enters the Kohn–Sham matrix as a GGA's does (Eq. 17):
//!
//! ```text
//! V_μν = ∫ [ F_n χ_μ χ_ν + 2 F_γ ∇n·∇(χ_μ χ_ν) ] dr
//! F_n = β + ∫ n′ Φ dr′ + n [ (∂κ/∂n) U + (∂ω₀/∂n) W ]                    (Eq. 18)
//! F_γ = n (∂ω₀/∂γ) W                                                     (Eq. 19)
//! U = −∫ n′ Φ [1/g + 1/(g + g′)] dr′                                     (Eq. 20)
//! W = −∫ n′ R² Φ [1/g + 1/(g + g′)] dr′                                  (Eq. 21)
//! ```
//!
//! On a quadrature these are exact statements about the double *sum*, not
//! only about the integral: `w_i F_n(r_i)` and `w_i F_γ(r_i)` are the partial
//! derivatives of the summed energy with respect to the density and the
//! squared gradient at point `i`, including the `i = j` term. The tests
//! difference the energy to check exactly that.
//!
//! # Cost, and the ceiling
//!
//! The double sum is evaluated as written: `N²` kernel evaluations for `N`
//! grid points with density above the cutoff, one division each, parallel
//! over the outer index with every outer point's sums written to its own slot
//! and folded serially — the result does not depend on the thread count.
//! [`MAX_POINTS`] bounds `N`. Because the integrand is smooth, the nonlocal
//! term is integrated on a coarser grid than the semilocal functional beside
//! it; the VV10 paper uses 75 radial shells and a 302-point sphere against
//! (99, 590) for the semilocal terms (Section V).
//!
//! # What is not here
//!
//! Nuclear gradients (Eqs. 22–26: the basis term, the weight derivatives and
//! the grid-displacement term with its own kernel `Q`), any response kernel,
//! and any screening or interpolation of the double sum.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::basis_eval::{self, BasisValues};
use crate::functional::DENSITY_CUTOFF;
use crate::grid::{GridSettings, MolecularGrid};

/// Most grid points with density above the cutoff the double sum accepts.
///
/// The cost is the square: at this ceiling, `4 × 10¹⁰` kernel evaluations.
/// It is a bound on time, not memory — the storage is a few doubles per
/// point — and it is refused rather than started.
pub const MAX_POINTS: usize = 200_000;

/// Outer points per parallel task of the double sum.
const OUTER_CHUNK: usize = 32;

/// Grid points per parallel task of the density and potential passes.
const POINT_CHUNK: usize = 256;

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("dft.nonlocal.{field}"),
        message: message.into(),
    }
}

/// The two parameters of VV10.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameters {
    b: f64,
    c: f64,
}

impl Parameters {
    /// `b` controls the short-range damping of the `R⁻⁶` asymptote (Eq. 9)
    /// and `c` the local band gap (Eq. 6), and through it the asymptotic
    /// `C₆` coefficients.
    ///
    /// # Errors
    /// Refuses a parameter that is not finite and positive.
    pub fn new(b: f64, c: f64) -> Result<Self> {
        if !(b.is_finite() && b > 0.0) {
            return Err(invalid(
                "b",
                format!("must be finite and positive; got {b}"),
            ));
        }
        if !(c.is_finite() && c > 0.0) {
            return Err(invalid(
                "c",
                format!("must be finite and positive; got {c}"),
            ));
        }
        Ok(Self { b, c })
    }

    /// The damping parameter `b`.
    #[must_use]
    pub fn b(&self) -> f64 {
        self.b
    }

    /// The gap parameter `C`.
    #[must_use]
    pub fn c(&self) -> f64 {
        self.c
    }

    /// `β = (1/32)(3/b²)^{3/4}` (Eq. 11): minus the nonlocal energy per
    /// electron of the uniform gas, which is independent of its density.
    #[must_use]
    pub fn beta(&self) -> f64 {
        (3.0 / (self.b * self.b)).powf(0.75) / 32.0
    }
}

/// The local quantities the kernel is built from, at one point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Local {
    /// `ω₀ = √(C γ²/n⁴ + 4πn/3)` (Eqs. 5, 6).
    pub omega0: f64,
    /// `κ = b (3π/2) [n/(9π)]^{1/6}` (Eq. 14).
    pub kappa: f64,
}

impl Local {
    /// The local quantities for density `n` and squared gradient `γ = |∇n|²`.
    /// The caller keeps `n` positive.
    #[must_use]
    pub fn at(parameters: Parameters, density: f64, gradient_squared: f64) -> Self {
        let pi = std::f64::consts::PI;
        let n2 = density * density;
        let ratio = gradient_squared / n2;
        Self {
            omega0: (parameters.c * ratio * ratio + 4.0 * pi * density / 3.0).sqrt(),
            kappa: parameters.b * 1.5 * pi * (density / (9.0 * pi)).powf(1.0 / 6.0),
        }
    }
}

/// The kernel `Φ(r, r′)` of Eq. (2) between two points a squared distance
/// `r2` apart.
#[must_use]
pub fn pair_kernel(a: Local, b: Local, r2: f64) -> f64 {
    let g = a.omega0 * r2 + a.kappa;
    let gp = b.omega0 * r2 + b.kappa;
    -1.5 / (g * gp * (g + gp))
}

/// A density sampled on a quadrature: the input of the grid-level functions.
#[derive(Debug, Clone, Copy)]
pub struct Samples<'a> {
    /// Point positions, in Bohr.
    pub points: &'a [[f64; 3]],
    /// Quadrature weights.
    pub weights: &'a [f64],
    /// Total electron density `n` at each point.
    pub density: &'a [f64],
    /// `γ = |∇n|²` at each point.
    pub gradient_squared: &'a [f64],
}

impl Samples<'_> {
    fn validate(&self) -> Result<()> {
        let n = self.points.len();
        if self.weights.len() != n || self.density.len() != n || self.gradient_squared.len() != n {
            return Err(invalid(
                "samples",
                "points, weights, density and squared gradient must have one entry per point",
            ));
        }
        let finite = self.points.iter().flatten().all(|v| v.is_finite())
            && self.weights.iter().all(|v| v.is_finite())
            && self.density.iter().all(|v| v.is_finite())
            && self.gradient_squared.iter().all(|v| v.is_finite());
        if !finite {
            return Err(invalid("samples", "every sampled value must be finite"));
        }
        if self.gradient_squared.iter().any(|&v| v < 0.0) {
            return Err(invalid("samples", "a squared gradient cannot be negative"));
        }
        Ok(())
    }
}

/// The points with density above the cutoff, packed for the double sum.
struct Active {
    /// Index of each active point in the caller's arrays.
    index: Vec<usize>,
    /// `[x, y, z, w n, ω₀, κ]` per active point.
    packed: Vec<[f64; 6]>,
}

impl Active {
    fn new(parameters: Parameters, samples: &Samples<'_>) -> Result<Self> {
        samples.validate()?;
        let mut index = Vec::new();
        let mut packed = Vec::new();
        for p in 0..samples.points.len() {
            let n = samples.density[p];
            if n < DENSITY_CUTOFF {
                continue;
            }
            let local = Local::at(parameters, n, samples.gradient_squared[p]);
            let [x, y, z] = samples.points[p];
            index.push(p);
            packed.push([x, y, z, samples.weights[p] * n, local.omega0, local.kappa]);
        }
        if packed.len() > MAX_POINTS {
            return Err(QError::Unsupported {
                what: format!(
                    "VV10 nonlocal correlation on {} grid points with density",
                    packed.len()
                ),
                hint: Some(format!(
                    "the double sum is evaluated directly and is bounded at {MAX_POINTS} points; \
                     use a coarser nonlocal grid"
                )),
            });
        }
        Ok(Self { index, packed })
    }

    fn bytes(points: usize) -> u64 {
        // The packed record, the index and the three sums per point.
        (points as u64).saturating_mul((size_of::<[f64; 6]>() + size_of::<usize>() + 24) as u64)
    }
}

/// What [`run`] returns: the energy and the two functional derivatives at
/// every point of the caller's quadrature.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampled {
    /// `E_c^VV10` of Eq. (13): the double sum and the `βN` term.
    pub energy: f64,
    /// The double sum alone, `½ ΣΣ w n Φ w′ n′` (Eq. 1).
    pub nonlocal: f64,
    /// `Σ w n` over the points above the cutoff: the `N` of the `βN` term.
    pub electrons: f64,
    /// `F_n` of Eq. (18) at each point; zero below the density cutoff.
    pub v_density: Vec<f64>,
    /// `F_γ` of Eq. (19) at each point; zero below the density cutoff.
    pub v_gradient: Vec<f64>,
    /// Points above the density cutoff: the `N` of the `N²` cost.
    pub active: usize,
}

/// For every active point `i`: `Σ_j (w n)_j Φ_ij`, `U_i` and `W_i`.
fn double_sum(ctx: &Ctx, active: &Active) -> Result<Vec<[f64; 3]>> {
    let packed = &active.packed;
    let mut sums = vec![[0.0_f64; 3]; packed.len()];
    sums.par_chunks_mut(OUTER_CHUNK)
        .enumerate()
        .try_for_each(|(chunk, out)| -> Result<()> {
            ctx.check_cancelled()?;
            for (offset, slot) in out.iter_mut().enumerate() {
                let [x, y, z, _, omega, kappa] = packed[chunk * OUTER_CHUNK + offset];
                let (mut kernel, mut u, mut w) = (0.0, 0.0, 0.0);
                for &[xj, yj, zj, wn, omega_j, kappa_j] in packed {
                    let (dx, dy, dz) = (x - xj, y - yj, z - zj);
                    let r2 = dz.mul_add(dz, dx.mul_add(dx, dy * dy));
                    let g = omega.mul_add(r2, kappa);
                    let gp = omega_j.mul_add(r2, kappa_j);
                    let gt = g + gp;
                    // One division per pair: Φ = −3/(2 g g′ gt) and
                    // 1/g + 1/gt = (g + gt) g′ / (g g′ gt).
                    let inverse = 1.0 / (g * gp * gt);
                    let phi = -1.5 * wn * inverse;
                    let a = phi * (g + gt) * gp * inverse;
                    kernel += phi;
                    u -= a;
                    w -= r2 * a;
                }
                *slot = [kernel, u, w];
            }
            Ok(())
        })?;
    Ok(sums)
}

/// The VV10 energy of a sampled density and its derivatives with respect to
/// the density and the squared gradient at every point.
///
/// `w_i · v_density[i]` and `w_i · v_gradient[i]` are the partial derivatives
/// of the returned energy with respect to `density[i]` and
/// `gradient_squared[i]`. Points with density below
/// [`DENSITY_CUTOFF`] take no part: they
/// add nothing to the energy and their derivatives are zero.
///
/// # Errors
/// Refuses mismatched or non-finite samples, more than [`MAX_POINTS`] points
/// with density, the per-point workspace over the memory budget, and
/// cancellation.
pub fn run(ctx: &Ctx, parameters: Parameters, samples: &Samples<'_>) -> Result<Sampled> {
    ctx.check_cancelled()?;
    let active = Active::new(parameters, samples)?;
    let _memory = Reservation::new(ctx, Active::bytes(active.packed.len()))?;
    let sums = double_sum(ctx, &active)?;
    ctx.check_cancelled()?;

    let pi = std::f64::consts::PI;
    let beta = parameters.beta();
    let points = samples.points.len();
    let (mut v_density, mut v_gradient) = (vec![0.0; points], vec![0.0; points]);
    let (mut nonlocal, mut electrons) = (0.0, 0.0);
    for ((&p, record), &[kernel, u, w]) in active.index.iter().zip(&active.packed).zip(&sums) {
        let (n, gamma) = (samples.density[p], samples.gradient_squared[p]);
        let (wn, omega0, kappa) = (record[3], record[4], record[5]);
        nonlocal += 0.5 * wn * kernel;
        electrons += wn;
        // κ ∝ n^{1/6}, and ω₀² = C γ²/n⁴ + 4πn/3.
        let d_kappa = kappa / (6.0 * n);
        let n4 = n * n * n * n;
        let d_omega_n =
            (4.0 * pi / 3.0 - 4.0 * parameters.c * gamma * gamma / (n4 * n)) / (2.0 * omega0);
        let d_omega_gamma = parameters.c * gamma / (n4 * omega0);
        v_density[p] = beta + kernel + n * (d_kappa * u + d_omega_n * w);
        v_gradient[p] = n * d_omega_gamma * w;
    }
    let energy = beta * electrons + nonlocal;
    if !(energy.is_finite()
        && v_density.iter().all(|v| v.is_finite())
        && v_gradient.iter().all(|v| v.is_finite()))
    {
        return Err(QError::Numeric {
            operation: "nonlocal::run".into(),
            message: "non-finite VV10 energy or potential".into(),
        });
    }
    Ok(Sampled {
        energy,
        nonlocal,
        electrons,
        v_density,
        v_gradient,
        active: active.packed.len(),
    })
}

/// The cross term of the double sum between two sampled densities,
/// `ΣΣ (w n)_i Φ_ij (w n)_j` with `i` over `a` and `j` over `b`, each point's
/// local quantities taken from its own density.
///
/// For two fragments far enough apart that neither density reaches the other,
/// this is the VV10 interaction energy at frozen fragment densities, and it
/// tends to `−C₆/R⁶` with [`c6`]'s coefficient.
///
/// # Errors
/// As [`run`].
pub fn interaction(
    ctx: &Ctx,
    parameters: Parameters,
    a: &Samples<'_>,
    b: &Samples<'_>,
) -> Result<f64> {
    ctx.check_cancelled()?;
    let (a, b) = (Active::new(parameters, a)?, Active::new(parameters, b)?);
    let rows: Vec<f64> = a
        .packed
        .par_chunks(OUTER_CHUNK)
        .map(|chunk| -> Result<Vec<f64>> {
            ctx.check_cancelled()?;
            Ok(chunk
                .iter()
                .map(|&[x, y, z, wn, omega, kappa]| {
                    let mut acc = 0.0;
                    for &[xj, yj, zj, wn_j, omega_j, kappa_j] in &b.packed {
                        let (dx, dy, dz) = (x - xj, y - yj, z - zj);
                        let r2 = dz.mul_add(dz, dx.mul_add(dx, dy * dy));
                        let g = omega.mul_add(r2, kappa);
                        let gp = omega_j.mul_add(r2, kappa_j);
                        acc += wn_j * -1.5 / (g * gp * (g + gp));
                    }
                    wn * acc
                })
                .collect())
        })
        .collect::<Result<Vec<Vec<f64>>>>()?
        .into_iter()
        .flatten()
        .collect();
    Ok(rows.iter().sum())
}

/// The asymptotic dispersion coefficient between two sampled densities,
///
/// ```text
/// C₆ = (3/2) ∬ n_A(r) n_B(r′) / { ω₀(r) ω₀(r′) [ω₀(r) + ω₀(r′)] } dr dr′
/// ```
///
/// which is the `R → ∞` limit of the kernel (Eq. 7) and Eq. (14) of the
/// local-polarizability paper with `ω_p² = 4πn`. It depends on `C` only: the
/// damping parameter `b` does not survive the limit.
///
/// # Errors
/// As [`run`], and refuses a `c` that is not finite and positive.
pub fn c6(ctx: &Ctx, c: f64, a: &Samples<'_>, b: &Samples<'_>) -> Result<f64> {
    ctx.check_cancelled()?;
    // `b` is irrelevant here; any valid value serves the shared validation.
    let parameters = Parameters::new(1.0, c)?;
    let (a, b) = (Active::new(parameters, a)?, Active::new(parameters, b)?);
    let rows: Vec<f64> = a
        .packed
        .par_chunks(OUTER_CHUNK)
        .map(|chunk| -> Result<Vec<f64>> {
            ctx.check_cancelled()?;
            Ok(chunk
                .iter()
                .map(|&[_, _, _, wn, omega, _]| {
                    let mut acc = 0.0;
                    for &[_, _, _, wn_j, omega_j, _] in &b.packed {
                        acc += wn_j / (omega * omega_j * (omega + omega_j));
                    }
                    wn * acc
                })
                .collect())
        })
        .collect::<Result<Vec<Vec<f64>>>>()?
        .into_iter()
        .flatten()
        .collect();
    Ok(1.5 * rows.iter().sum::<f64>())
}

/// The total density and its squared gradient on a grid, from a density
/// matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct DensitySamples {
    /// `n(r_p) = Σ_μν P_μν χ_μ χ_ν`.
    pub density: Vec<f64>,
    /// `∇n(r_p) = 2 Σ_μν P_μν χ_μ ∇χ_ν` for the symmetric `P` given.
    pub gradient: Vec<[f64; 3]>,
    /// `γ = |∇n|²`.
    pub gradient_squared: Vec<f64>,
}

/// What [`Vv10::evaluate`] returns.
#[derive(Debug, Clone)]
pub struct NonlocalValue {
    /// `E_c^VV10` of Eq. (13).
    pub energy: f64,
    /// `V_μν` of Eq. (17): the same matrix for both spins, the functional
    /// depending on the total density only.
    pub potential: Matrix<f64>,
    /// Electrons the nonlocal grid recovers above the density cutoff.
    pub electrons: f64,
    /// Grid points above the density cutoff.
    pub active: usize,
}

/// VV10 on a molecular grid of its own, for a Gaussian basis.
///
/// Holds the grid and the basis values and gradients on it, built once.
pub struct Vv10 {
    parameters: Parameters,
    grid: MolecularGrid,
    positions: Vec<[f64; 3]>,
    values: BasisValues,
}

impl std::fmt::Debug for Vv10 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vv10")
            .field("parameters", &self.parameters)
            .field("points", &self.grid.len())
            .field("nbf", &self.values.nbf)
            .finish_non_exhaustive()
    }
}

impl Vv10 {
    /// Build the nonlocal grid for `mol` and tabulate the basis on it.
    ///
    /// # Errors
    /// Refuses a grid of more than [`MAX_POINTS`] points, and propagates the
    /// grid builder's refusals, the basis table's budget admission and
    /// cancellation.
    pub fn new(
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        parameters: Parameters,
        settings: GridSettings,
    ) -> Result<Self> {
        Self::on_grid(
            ctx,
            basis,
            parameters,
            MolecularGrid::build(ctx, mol, settings)?,
        )
    }

    /// The nonlocal term on a grid the caller built, as
    /// [`crate::contribution::XcContribution::on_grid`] is for the semilocal
    /// one: for a comparison of grid schemes.
    ///
    /// # Errors
    /// As [`Vv10::new`], for the grid given.
    pub fn on_grid(
        ctx: &Ctx,
        basis: &BasisSet,
        parameters: Parameters,
        grid: MolecularGrid,
    ) -> Result<Self> {
        if grid.len() > MAX_POINTS {
            return Err(QError::Unsupported {
                what: format!(
                    "VV10 nonlocal correlation on a grid of {} points",
                    grid.len()
                ),
                hint: Some(format!(
                    "the double sum is evaluated directly and is bounded at {MAX_POINTS} points; \
                     use a coarser nonlocal grid"
                )),
            });
        }
        let values = basis_eval::evaluate(ctx, basis, &grid.points, true)?;
        let positions = grid.points.iter().map(|p| [p.x, p.y, p.z]).collect();
        Ok(Self {
            parameters,
            grid,
            positions,
            values,
        })
    }

    /// The parameters in use.
    #[must_use]
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }

    /// The nonlocal grid.
    #[must_use]
    pub fn grid(&self) -> &MolecularGrid {
        &self.grid
    }

    /// Point positions of the nonlocal grid, in Bohr, in grid order.
    #[must_use]
    pub fn positions(&self) -> &[[f64; 3]] {
        &self.positions
    }

    /// Number of grid points.
    #[must_use]
    pub fn points(&self) -> usize {
        self.grid.len()
    }

    /// Transient storage one [`Self::evaluate`] reserves: the packed points
    /// and sums of the double sum, and the potential's scratch.
    #[must_use]
    pub fn workspace_bytes(&self) -> u64 {
        let points = self.grid.len();
        Active::bytes(points).saturating_add(self.potential_bytes())
    }

    fn potential_bytes(&self) -> u64 {
        let (points, nbf) = (self.grid.len() as u64, self.values.nbf as u64);
        points
            .saturating_mul(nbf)
            .saturating_mul(size_of::<f64>() as u64)
            .saturating_add(nbf.saturating_mul(nbf).saturating_mul(16))
    }

    fn check_density(&self, total: &Matrix<f64>) -> Result<()> {
        let n = self.values.nbf;
        if total.rows() != n || total.cols() != n {
            return Err(invalid(
                "density",
                format!(
                    "the density is {}×{} but the basis has {n} functions",
                    total.rows(),
                    total.cols()
                ),
            ));
        }
        if !total.all_finite() {
            return Err(invalid("density", "the density matrix must be finite"));
        }
        let scale = total.max_abs().max(1.0);
        if !total.is_symmetric(1e-10 * scale) {
            return Err(invalid("density", "the density matrix must be symmetric"));
        }
        Ok(())
    }

    /// The total density and its gradient at every grid point.
    ///
    /// # Errors
    /// Refuses a density matrix of the wrong shape, non-finite or not
    /// symmetric, and propagates cancellation.
    pub fn sample(&self, ctx: &Ctx, total: &Matrix<f64>) -> Result<DensitySamples> {
        self.check_density(total)?;
        let nbf = self.values.nbf;
        let points = self.grid.len();
        let gradients = self
            .values
            .gradients
            .as_deref()
            .ok_or_else(|| QError::Internal {
                location: "nonlocal::sample".into(),
                message: "the basis table was built without gradients".into(),
            })?;
        let mut records = vec![[0.0_f64; 4]; points];
        records
            .par_chunks_mut(POINT_CHUNK)
            .enumerate()
            .try_for_each(|(chunk, out)| -> Result<()> {
                ctx.check_cancelled()?;
                let mut row = vec![0.0; nbf];
                for (offset, slot) in out.iter_mut().enumerate() {
                    let p = chunk * POINT_CHUNK + offset;
                    let phi = self.values.row(p);
                    // row[μ] = Σ_ν P_μν χ_ν, in ascending ν.
                    row.fill(0.0);
                    for (nu, &phi_nu) in phi.iter().enumerate() {
                        if phi_nu == 0.0 {
                            continue;
                        }
                        for (r, &element) in row.iter_mut().zip(total.column(nu)) {
                            *r += element * phi_nu;
                        }
                    }
                    let grads = &gradients[p * nbf * 3..(p + 1) * nbf * 3];
                    let (mut n, mut g) = (0.0, [0.0; 3]);
                    for mu in 0..nbf {
                        n += phi[mu] * row[mu];
                        for axis in 0..3 {
                            g[axis] += 2.0 * row[mu] * grads[mu * 3 + axis];
                        }
                    }
                    *slot = [n, g[0], g[1], g[2]];
                }
                Ok(())
            })?;
        Ok(DensitySamples {
            density: records.iter().map(|r| r[0]).collect(),
            gradient: records.iter().map(|r| [r[1], r[2], r[3]]).collect(),
            gradient_squared: records
                .iter()
                .map(|r| r[3].mul_add(r[3], r[1].mul_add(r[1], r[2] * r[2])))
                .collect(),
        })
    }

    /// The VV10 energy and Kohn–Sham matrix of a total (spin-summed) density.
    ///
    /// The matrix is the derivative of the returned energy with respect to
    /// the density matrix with every element taken as independent,
    /// `V_μν = ∂E/∂P_μν`, symmetric — the convention of the semilocal
    /// potential beside it.
    ///
    /// # Errors
    /// As [`Self::sample`] and [`run`]; refuses the potential's scratch over
    /// the memory budget.
    pub fn evaluate(&self, ctx: &Ctx, total: &Matrix<f64>) -> Result<NonlocalValue> {
        let sampled = self.sample(ctx, total)?;
        let kernel = run(
            ctx,
            self.parameters,
            &Samples {
                points: &self.positions,
                weights: &self.grid.weights,
                density: &sampled.density,
                gradient_squared: &sampled.gradient_squared,
            },
        )?;
        let nbf = self.values.nbf;
        let points = self.grid.len();
        let gradients = self
            .values
            .gradients
            .as_deref()
            .ok_or_else(|| QError::Internal {
                location: "nonlocal::evaluate".into(),
                message: "the basis table was built without gradients".into(),
            })?;

        // V = M + Mᵀ with M_μν = Σ_p a_pμ χ_pν and
        // a_pμ = w_p [½ F_n χ_μ + 2 F_γ ∇n·∇χ_μ].
        let bytes = self.potential_bytes();
        let _memory = Reservation::new(ctx, bytes)?;
        let mut a = vec![0.0_f64; points * nbf];
        a.par_chunks_mut(POINT_CHUNK * nbf)
            .enumerate()
            .try_for_each(|(chunk, out)| -> Result<()> {
                ctx.check_cancelled()?;
                for (offset, row) in out.chunks_mut(nbf).enumerate() {
                    let p = chunk * POINT_CHUNK + offset;
                    let weight = self.grid.weights[p];
                    let local = 0.5 * weight * kernel.v_density[p];
                    let scale = 2.0 * weight * kernel.v_gradient[p];
                    if local == 0.0 && scale == 0.0 {
                        continue;
                    }
                    let phi = self.values.row(p);
                    let grads = &gradients[p * nbf * 3..(p + 1) * nbf * 3];
                    let g = sampled.gradient[p];
                    for mu in 0..nbf {
                        let directional = g[2].mul_add(
                            grads[mu * 3 + 2],
                            g[0].mul_add(grads[mu * 3], g[1] * grads[mu * 3 + 1]),
                        );
                        row[mu] = local * phi[mu] + scale * directional;
                    }
                }
                Ok(())
            })?;
        let mut m = vec![0.0_f64; nbf * nbf];
        m.par_chunks_mut(nbf)
            .enumerate()
            .try_for_each(|(nu, column)| -> Result<()> {
                ctx.check_cancelled()?;
                for p in 0..points {
                    let phi_nu = self.values.values[p * nbf + nu];
                    if phi_nu == 0.0 {
                        continue;
                    }
                    for (slot, &value) in column.iter_mut().zip(&a[p * nbf..(p + 1) * nbf]) {
                        *slot += value * phi_nu;
                    }
                }
                Ok(())
            })?;
        let mut potential = Matrix::zeros(nbf, nbf);
        for mu in 0..nbf {
            for nu in 0..=mu {
                let value = m[nu * nbf + mu] + m[mu * nbf + nu];
                potential.set(mu, nu, value);
                potential.set(nu, mu, value);
            }
        }
        Ok(NonlocalValue {
            energy: kernel.energy,
            potential,
            electrons: kernel.electrons,
            active: kernel.active,
        })
    }
}
