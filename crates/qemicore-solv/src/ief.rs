//! The integral-equation-formalism polarisable continuum (IEF-PCM) response,
//! isotropic dielectric, on the smooth cavity of [`crate::cavity`].
//!
//! # The equation
//!
//! For a homogeneous isotropic dielectric `ε` outside the cavity, the
//! apparent surface charge `q` induced by a solute potential `V` solves
//!
//! ```text
//! [ 2π (ε+1)/(ε−1) I − D A ] S q = −[ 2π I − D A ] V
//! ```
//!
//! with `S` the surface Coulomb matrix of [`crate::cpcm::coulomb_matrix`],
//! `A` the diagonal of element areas and `D` the double-layer matrix
//!
//! ```text
//! D_ij = ∂/∂n_j 1/|r_i − r_j| = n_j·(r_i − r_j)/|r_i − r_j|³      (i ≠ j)
//! ```
//!
//! — written here with the same Gaussian smearing as `S`, so that
//! `D_ij = −g(ζ_ij, r_ij) n_j·(r_i − r_j)` with `g` the radial slope of the
//! smeared kernel; far apart the two agree to the bit.
//!
//! # The sign convention, fixed by an identity
//!
//! For a point on a smooth closed surface, `∫ ∂/∂n' 1/|r − r'| dS' = −2π`
//! with this `D`. The diagonal is therefore not computed from a formula but
//! *defined* by that identity row by row,
//!
//! ```text
//! (D A)_ii = −2π − Σ_{j≠i} D_ij a_j
//! ```
//!
//! which makes a uniform surface potential an exact eigenvector of `D A` on
//! any discretised surface. On a sphere the continuous operator has
//! eigenvalue `−2π/(2l+1)` on the spherical harmonics of degree `l`, and the
//! equation above then gives `S q = −(l+1)(ε−1)/((l+1)ε + l) V` for each
//! `l`: `(ε−1)/ε` for a monopole, the Onsager factor `2(ε−1)/(2ε+1)` for a
//! dipole, and Kirkwood's factors for every higher multipole. That is the
//! exact dielectric answer, which C-PCM reproduces only for `l = 0`. The
//! tests check the series against Kirkwood's closed form for off-centre
//! charges at a low dielectric constant, where the two models differ most.
//!
//! As `ε → ∞` the left-hand bracket becomes the right-hand one and the
//! equation becomes the conductor's, `S q = −V`.
//!
//! # Symmetrising the response
//!
//! The discretised response `Q = −S⁻¹ [2π(ε+1)/(ε−1) I − D A]⁻¹ [2π I − D A]`
//! is not exactly symmetric. The energy `E = ½ Vᵀ Q V` depends only on its
//! symmetric part, so `Q` is replaced by `½(Q + Qᵀ)`: the energy at a given
//! potential is unchanged, the charges become `∂E/∂V`, and the Fock term
//! built from them is the exact derivative of the energy, which is what makes
//! the term variational in the SCF.
//!
//! # Cost and ceiling
//!
//! The response matrix is formed once per geometry: one LU factorisation of
//! the `K × K` IEF matrix, one Cholesky factorisation of `S`, and `K`
//! right-hand sides through both, solved in parallel, one column per task,
//! so the result is the same bits at any thread count. Four `K × K` matrices
//! are alive at the peak and one is kept. [`MAX_ELEMENTS`] bounds `K`.
//! [`IefField::with_solver`] lifts that bound with matrix-free Krylov solves
//! ([`crate::krylov`]), at four solves per set of charges and `O(K)` memory.
//!
//! # Gradient
//!
//! [`IefField`]'s response derivative at fixed potential is
//! `Vᵀ ∂Q V = −aᵀ ∂S u + bᵀ ∂(D A) w` (derived on `response_gradient`);
//! [`crate::smd::Smd::gradient`] adds the potential's own derivative.
//!
//! # The double layer's diagonal
//!
//! The row-sum diagonal above is the default. On a union of spheres an
//! element switched off inside another sphere sees an interior row sum near
//! `−4π`, so its diagonal tends to `+2π` and the IEF matrix's diagonal to
//! `4π/(ε−1)` or below zero: the sum-rule breakdown Lange and Herbert (2010,
//! sec. IV B) describe. [`Diagonal::SelfField`] is their eq 3.8 instead,
//! opt-in through [`IefField::with_options`].

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

use crate::cavity::{Cavity, smeared_coulomb_slope};
use crate::cpcm::{
    ClassicalSolvation, SoluteCharge, coulomb_matrix, solute_potential, validate_solute,
};
use crate::krylov::{self, KrylovSettings, SolveStats, Solver, SurfaceOperators};
use crate::linear::{Cholesky, Lu};
use crate::potential::{Held, bytes_of};

/// The most surface elements the IEF-PCM response is formed for.
///
/// Four dense `K × K` matrices are alive while it is built: 134 MiB at the
/// ceiling, and about `3 K³ ≈ 2.6e10` floating-point operations. The C-PCM
/// solver's own ceiling, [`crate::cavity::MAX_SURFACE_ELEMENTS`], is twice
/// this because it factorises one symmetric matrix.
pub const MAX_ELEMENTS: usize = 2048;

/// The isotropic IEF-PCM response of one cavity at one dielectric constant.
#[derive(Debug)]
pub struct IefField {
    cavity: Cavity,
    /// `½(Q + Qᵀ)`, row-major; empty in vacuum and on the iterative path.
    response: Vec<f64>,
    epsilon: f64,
    /// The matrix-free operators, when the response is not formed.
    iterative: Option<Box<Iterative>>,
    /// Whether the double layer's diagonal is the self-field one rather
    /// than the row-sum identity's.
    self_field: bool,
    _held: Held,
}

/// The iterative path's state: operators, Jacobi preconditioners for `S`
/// and for the IEF matrix (whose transpose has the same diagonal).
#[derive(Debug)]
struct Iterative {
    operators: SurfaceOperators,
    coulomb_inverse: Vec<f64>,
    system_inverse: Vec<f64>,
    settings: KrylovSettings,
}

/// `(D A)` for `cavity`, row-major, with the diagonal from the row-sum
/// identity. Rows are built in parallel, each writing only itself, and each
/// row's own sum is serial, so the matrix is the same bits at any thread
/// count.
///
/// # Errors
/// Returns [`QError::Cancelled`] on cancellation.
pub(crate) fn double_layer(ctx: &Ctx, cavity: &Cavity) -> Result<Vec<f64>> {
    let n = cavity.len();
    let (positions, normals, areas, exponents) = (
        cavity.positions(),
        cavity.normals(),
        cavity.areas(),
        cavity.exponents(),
    );
    let mut matrix = vec![0.0; n * n];
    matrix
        .par_chunks_mut(n)
        .enumerate()
        .try_for_each(|(i, row)| -> Result<()> {
            if i % 64 == 0 {
                ctx.check_cancelled()?;
            }
            let mut off_diagonal = 0.0;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let delta = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let distance =
                    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                let combined = exponents[i] * exponents[j]
                    / (exponents[i] * exponents[i] + exponents[j] * exponents[j]).sqrt();
                let projection =
                    normals[j][0] * delta[0] + normals[j][1] * delta[1] + normals[j][2] * delta[2];
                let value = -smeared_coulomb_slope(combined, distance) * projection * areas[j];
                row[j] = value;
                off_diagonal += value;
            }
            row[i] = -2.0 * PI - off_diagonal;
            Ok(())
        })?;
    Ok(matrix)
}

/// `(D A)_ii` from the element's own Gaussian self-field, the SWIG choice
/// of Lange and Herbert (2010, eq 3.8): `D_ii = −ζ_i √(2/π) / (2 R_I)` with
/// `R_I` the radius of the element's sphere, times its area `a_i`.
///
/// `D_ii = S_ii / (2R)` is the self-interaction of a uniform charge on a
/// patch of a sphere of radius `R` — on a sphere the double-layer kernel is
/// `−1/(2R)` times the Coulomb kernel — with the Gaussian self-potential
/// `ζ_i √(2/π)` for `S_ii` *before* the switching function divides it.
/// Unlike the row-sum diagonal it does not depend on the other elements: an
/// element switched off inside another sphere, whose off-diagonal row sums
/// to about `−4π` (an interior point), keeps a vanishing diagonal instead of
/// a diagonal near `+2π` that drives the IEF matrix's diagonal towards zero.
pub(crate) fn self_field_diagonal(cavity: &Cavity, i: usize) -> f64 {
    let radius = cavity.spheres()[cavity.owners()[i]].radius;
    -cavity.exponents()[i] * (2.0 / PI).sqrt() * cavity.areas()[i] / (2.0 * radius)
}

impl IefField {
    /// Form the symmetrised IEF-PCM response of `cavity` for dielectric
    /// constant `epsilon`.
    ///
    /// `ε = 1` is accepted as vacuum: nothing is formed and every charge is
    /// zero.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] unless `epsilon` is finite and at
    /// least 1; [`QError::Unsupported`] above [`MAX_ELEMENTS`] elements;
    /// [`QError::MemoryExceeded`] if the four matrices do not fit the budget;
    /// [`QError::Numeric`] if either factorisation fails; and
    /// [`QError::Cancelled`] on cancellation.
    pub fn new(ctx: &Ctx, cavity: Cavity, epsilon: f64) -> Result<Self> {
        Self::formed(ctx, cavity, epsilon, false)
    }

    /// [`IefField::new`], with the double layer's diagonal from the row-sum
    /// identity (`self_field = false`, the default) or from the element's
    /// own Gaussian self-field ([`self_field_diagonal`]).
    fn formed(ctx: &Ctx, cavity: Cavity, epsilon: f64, self_field: bool) -> Result<Self> {
        ctx.check_cancelled()?;
        if !(epsilon.is_finite() && epsilon >= 1.0) {
            return Err(QError::InvalidInput {
                field: "solvent.epsilon".into(),
                message: format!(
                    "the dielectric constant must be finite and at least 1 (1 is vacuum), \
                     got {epsilon}"
                ),
            });
        }
        let n = cavity.len();
        if n > MAX_ELEMENTS {
            return Err(QError::Unsupported {
                what: format!(
                    "an IEF-PCM response for {n} surface elements (at most {MAX_ELEMENTS})"
                ),
                hint: Some(
                    "the response is formed densely, at O(K^3); lower the cavity frequency".into(),
                ),
            });
        }
        // Validated above to be at least 1, so this is exactly ε = 1.
        if epsilon <= 1.0 {
            return Ok(Self {
                cavity,
                response: Vec::new(),
                epsilon,
                iterative: None,
                self_field,
                _held: Held::new(ctx, 0)?,
            });
        }
        let kept = Held::new(ctx, bytes_of(n, n)?)?;
        let response = {
            let _scratch = Held::new(ctx, bytes_of(3 * n, n)?)?;
            let mut layer = double_layer(ctx, &cavity)?;
            if self_field {
                for i in 0..n {
                    layer[i * n + i] = self_field_diagonal(&cavity, i);
                }
            }
            let diagonal = 2.0 * PI * (epsilon + 1.0) / (epsilon - 1.0);
            let mut system: Vec<f64> = layer.iter().map(|v| -v).collect();
            for i in 0..n {
                system[i * n + i] += diagonal;
            }
            let lu = Lu::factor(ctx, system, n)?;
            let coulomb = Cholesky::factor(ctx, coulomb_matrix(ctx, &cavity)?, n)?;
            // Row j of `columns` becomes column j of Q: the solution for the
            // right-hand side 2π e_j − (D A) e_j.
            let mut columns = vec![0.0; n * n];
            columns
                .par_chunks_mut(n)
                .enumerate()
                .try_for_each(|(j, column)| -> Result<()> {
                    if j % 64 == 0 {
                        ctx.check_cancelled()?;
                    }
                    for (i, value) in column.iter_mut().enumerate() {
                        *value = -layer[i * n + j];
                    }
                    column[j] += 2.0 * PI;
                    lu.solve(column);
                    coulomb.solve(column);
                    for value in column.iter_mut() {
                        *value = -*value;
                    }
                    Ok(())
                })?;
            // `columns` holds Qᵀ; symmetrise it in place.
            for i in 0..n {
                for j in 0..i {
                    let mean = 0.5 * (columns[i * n + j] + columns[j * n + i]);
                    columns[i * n + j] = mean;
                    columns[j * n + i] = mean;
                }
            }
            columns
        };
        Ok(Self {
            cavity,
            response,
            epsilon,
            iterative: None,
            self_field,
            _held: kept,
        })
    }

    /// The cavity.
    #[must_use]
    pub fn cavity(&self) -> &Cavity {
        &self.cavity
    }

    /// The dielectric constant.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Whether this is the vacuum (`ε = 1`), where every charge is zero.
    #[must_use]
    pub fn is_vacuum(&self) -> bool {
        // Validated at construction to be at least 1, so this is ε = 1.
        self.epsilon <= 1.0
    }

    /// Surface charges `q = ½(Q + Qᵀ) V` for a solute potential `V`.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if `potential` has the wrong length or a
    /// non-finite entry.
    pub fn charges(&self, potential: &[f64]) -> Result<Vec<f64>> {
        let n = self.cavity.len();
        if potential.len() != n || potential.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "ief::charges".into(),
                message: format!(
                    "the solute potential must be {n} finite values, one per surface element"
                ),
            });
        }
        if self.is_vacuum() {
            return Ok(vec![0.0; n]);
        }
        if self.iterative.is_some() {
            return Ok(self.solve(potential)?.0);
        }
        Ok(self
            .response
            .chunks_exact(n)
            .map(|row| row.iter().zip(potential).map(|(q, v)| q * v).sum())
            .collect())
    }
}

/// The radial curvature of the smeared kernel: `(1/r) d/dr` of
/// [`smeared_coulomb_slope`], branch by branch as that function is written,
/// so that the double layer's derivative is the derivative of the double
/// layer actually computed.
///
/// Below `κr = ½` the slope's truncated Maclaurin series is differentiated
/// term by term; up to `κr = 6` it is `−(2κ² G + 3 g)/r²` with
/// `G = (2κ/√π) e^{−κ²r²}` and `g` the slope; beyond, `3/r⁵`. Finite at
/// `r = 0`.
pub(crate) fn smeared_coulomb_curvature(kappa: f64, r: f64) -> f64 {
    let x = kappa * r;
    if x < 0.5 {
        // The slope is κ³ (2/√π) Σ_{n≥1} c_n x^{2n−2}; its (1/r) d/dr is
        // κ⁵ (2/√π) Σ_{n≥2} c_n (2n−2) x^{2n−4}.
        let square = x * x;
        let mut power = 1.0;
        let mut factorial = 1.0;
        let mut sum = 0.0;
        for n in 1..16_u32 {
            factorial *= f64::from(n);
            if n >= 2 {
                let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
                let coefficient = sign * 2.0 * f64::from(n) / (factorial * f64::from(2 * n + 1));
                sum += coefficient * f64::from(2 * n - 2) * power;
                power *= square;
            }
        }
        kappa.powi(5) * std::f64::consts::FRAC_2_SQRT_PI * sum
    } else if x < 6.0 {
        let gaussian = kappa * std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp();
        -(2.0 * kappa * kappa * gaussian + 3.0 * smeared_coulomb_slope(kappa, r)) / (r * r)
    } else {
        3.0 / r.powi(5)
    }
}

impl Iterative {
    /// `Λ x` or `Λᵀ x`, `Λ = diagonal I − D A`.
    fn system(&self, diagonal: f64, x: &[f64], y: &mut [f64], transposed: bool) -> Result<()> {
        self.operators.layer(x, y, transposed)?;
        for (yi, xi) in y.iter_mut().zip(x) {
            *yi = diagonal * xi - *yi;
        }
        Ok(())
    }

    /// `Q V` and `Qᵀ V` by four solves, with their combined statistics.
    fn both(
        &self,
        ctx: &Ctx,
        epsilon: f64,
        potential: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, SolveStats)> {
        let n = potential.len();
        let diagonal = 2.0 * PI * (epsilon + 1.0) / (epsilon - 1.0);
        let coulomb = |x: &[f64], y: &mut [f64]| {
            self.operators.coulomb(x, y);
            Ok(())
        };
        let forward_system = |x: &[f64], y: &mut [f64]| self.system(diagonal, x, y, false);
        let backward_system = |x: &[f64], y: &mut [f64]| self.system(diagonal, x, y, true);
        let mut layer = vec![0.0; n];
        // Q V = −S⁻¹ Λ⁻¹ R V.
        self.operators.layer(potential, &mut layer, false)?;
        let right: Vec<f64> = potential
            .iter()
            .zip(&layer)
            .map(|(v, m)| 2.0 * PI * v - m)
            .collect();
        let (y, i1, r1) = krylov::gmres(
            ctx,
            &forward_system,
            &self.system_inverse,
            &right,
            self.settings,
        )?;
        let (mut forward, i2, r2) =
            krylov::conjugate_gradient(ctx, &coulomb, &self.coulomb_inverse, &y, self.settings)?;
        for value in &mut forward {
            *value = -*value;
        }
        // Qᵀ V = −Rᵀ Λ⁻ᵀ S⁻¹ V.
        let (a, i3, r3) = krylov::conjugate_gradient(
            ctx,
            &coulomb,
            &self.coulomb_inverse,
            potential,
            self.settings,
        )?;
        let (z, i4, r4) = krylov::gmres(
            ctx,
            &backward_system,
            &self.system_inverse,
            &a,
            self.settings,
        )?;
        self.operators.layer(&z, &mut layer, true)?;
        let backward = z
            .iter()
            .zip(&layer)
            .map(|(z, m)| -(2.0 * PI * z - m))
            .collect();
        Ok((
            forward,
            backward,
            SolveStats {
                iterations: i1 + i2 + i3 + i4,
                relative_residual: r1.max(r2).max(r3).max(r4),
                energy_error: 0.0,
            },
        ))
    }
}

/// How the diagonal of the double layer `D A` is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Diagonal {
    /// The row-sum identity `(D A)_ii = −2π − Σ_{j≠i} (D A)_ij`: the default,
    /// exact for a uniform potential on any surface and for Kirkwood's series
    /// on a sphere. On a union of spheres an element switched off inside
    /// another sphere has an interior row sum near `−4π`, so its diagonal
    /// approaches `+2π` and the IEF matrix's diagonal `2π(ε+1)/(ε−1) −
    /// (D A)_ii` approaches `4π/(ε−1)` or crosses zero; the energy then has
    /// sharp features where such elements fade (Lange and Herbert 2010, sec.
    /// IV B, call this the sum-rule breakdown).
    #[default]
    RowSum,
    /// The element's own Gaussian self-field, `D_ii = −ζ_i √(2/π)/(2R_I)`
    /// times `a_i` (Lange and Herbert 2010, eq 3.8, their SWIG): independent
    /// of the other elements and vanishing with the element's area, so a
    /// fading element decouples. Exact uniform-potential and Kirkwood
    /// identities are traded for that; the Born ion is reproduced to the
    /// discretisation error (tested).
    SelfField,
}

/// Everything about how the IEF-PCM response is formed besides the cavity
/// and `ε`. The default is [`IefField::new`]'s: dense, row-sum diagonal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The surface solver.
    pub solver: Solver,
    /// The double layer's diagonal.
    pub diagonal: Diagonal,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            solver: Solver::Dense,
            diagonal: Diagonal::RowSum,
        }
    }
}

/// The four vectors of the response's adjoint at potential `V`:
/// `a = S⁻¹ V`, `u = Q V` (unsymmetrised), `b = Λ⁻ᵀ a` and `w = V − Λ⁻¹ R V`,
/// with `Λ = 2π(ε+1)/(ε−1) I − D A` and `R = 2π I − D A`.
struct Adjoint {
    a: Vec<f64>,
    u: Vec<f64>,
    b: Vec<f64>,
    w: Vec<f64>,
}

impl IefField {
    /// Prepare the IEF-PCM response of `cavity` with the surface solver
    /// `solver`: the dense formation of [`IefField::new`], or restarted GMRES
    /// on the IEF matrix and conjugate gradients on `S`, matrix-free
    /// ([`crate::krylov`]), which form no `K × K` matrix and accept up to
    /// [`krylov::MAX_ELEMENTS`] elements. [`Solver::Automatic`] is dense up
    /// to [`MAX_ELEMENTS`] and iterative above.
    ///
    /// The symmetrised charges `½(Q + Qᵀ) V` then cost four solves per
    /// potential: `Q V` by a GMRES and a CG solve, `Qᵀ V` by a CG and a
    /// transposed GMRES solve. The path reserves `(restart + 6) K` values plus
    /// two preconditioners and the double layer's diagonal.
    ///
    /// # Errors
    /// As [`IefField::new`], with [`krylov::MAX_ELEMENTS`] as the iterative
    /// ceiling, and [`QError::InvalidInput`] for invalid solver settings.
    pub fn with_solver(ctx: &Ctx, cavity: Cavity, epsilon: f64, solver: Solver) -> Result<Self> {
        Self::with_options(
            ctx,
            cavity,
            epsilon,
            Options {
                solver,
                diagonal: Diagonal::RowSum,
            },
        )
    }

    /// As [`IefField::with_solver`], with the double layer's diagonal chosen
    /// as well ([`Diagonal`]). [`Options::default`] is [`IefField::new`].
    ///
    /// # Errors
    /// As [`IefField::with_solver`].
    pub fn with_options(ctx: &Ctx, cavity: Cavity, epsilon: f64, options: Options) -> Result<Self> {
        let n = cavity.len();
        let self_field = options.diagonal == Diagonal::SelfField;
        let settings = match options.solver {
            Solver::Dense => return Self::formed(ctx, cavity, epsilon, self_field),
            Solver::Automatic(_) if n <= MAX_ELEMENTS => {
                return Self::formed(ctx, cavity, epsilon, self_field);
            }
            Solver::Krylov(settings) | Solver::Automatic(settings) => settings,
        };
        ctx.check_cancelled()?;
        settings.validate()?;
        if !(epsilon.is_finite() && epsilon >= 1.0) {
            return Err(QError::InvalidInput {
                field: "solvent.epsilon".into(),
                message: format!(
                    "the dielectric constant must be finite and at least 1 (1 is vacuum), \
                     got {epsilon}"
                ),
            });
        }
        if n > krylov::MAX_ELEMENTS {
            return Err(QError::Unsupported {
                what: format!(
                    "an iterative IEF-PCM solve for {n} surface elements (at most {})",
                    krylov::MAX_ELEMENTS
                ),
                hint: Some("lower the cavity frequency".into()),
            });
        }
        if epsilon <= 1.0 {
            return Self::formed(ctx, cavity, epsilon, self_field);
        }
        let held = Held::new(
            ctx,
            settings.workspace_bytes(n)?.saturating_add(bytes_of(3, n)?),
        )?;
        let layer = if self_field {
            krylov::Layer::SelfField
        } else {
            krylov::Layer::RowSum
        };
        let operators = SurfaceOperators::new(ctx, cavity.clone(), layer)?;
        let coulomb_inverse = operators
            .coulomb_diagonal()
            .iter()
            .map(|d| 1.0 / d)
            .collect();
        let diagonal = 2.0 * PI * (epsilon + 1.0) / (epsilon - 1.0);
        let system_inverse = operators
            .layer_diagonal()
            .iter()
            .map(|d| 1.0 / (diagonal - d))
            .collect();
        Ok(Self {
            cavity,
            response: Vec::new(),
            epsilon,
            iterative: Some(Box::new(Iterative {
                operators,
                coulomb_inverse,
                system_inverse,
                settings,
            })),
            self_field,
            _held: held,
        })
    }

    /// Whether the response is solved iteratively.
    #[must_use]
    pub fn is_iterative(&self) -> bool {
        self.iterative.is_some()
    }

    /// Surface charges for `potential`, as [`IefField::charges`], with what
    /// the iterative solves did: `None` on the dense path and in vacuum.
    ///
    /// # Errors
    /// As [`IefField::charges`], and [`QError::Numeric`] without convergence.
    pub fn solve(&self, potential: &[f64]) -> Result<(Vec<f64>, Option<SolveStats>)> {
        let Some(iterative) = self.iterative.as_ref() else {
            return Ok((self.charges(potential)?, None));
        };
        let n = self.cavity.len();
        if potential.len() != n || potential.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "ief::charges".into(),
                message: format!(
                    "the solute potential must be {n} finite values, one per surface element"
                ),
            });
        }
        let ctx = Ctx::new();
        let (forward, backward, stats) = iterative.both(&ctx, self.epsilon, potential)?;
        let charges: Vec<f64> = forward
            .iter()
            .zip(&backward)
            .map(|(f, b)| 0.5 * (f + b))
            .collect();
        let size = charges.iter().map(|v| v * v).sum::<f64>().sqrt()
            * potential.iter().map(|v| v * v).sum::<f64>().sqrt();
        Ok((
            charges,
            Some(SolveStats {
                energy_error: 0.5 * size * stats.relative_residual,
                ..stats
            }),
        ))
    }

    /// The adjoint vectors of the response at `potential`, by whichever
    /// solver the field uses (the dense path re-forms its factors: the
    /// energy keeps only the symmetrised response).
    fn adjoint(&self, ctx: &Ctx, potential: &[f64]) -> Result<Adjoint> {
        let n = self.cavity.len();
        let diagonal = 2.0 * PI * (self.epsilon + 1.0) / (self.epsilon - 1.0);
        if let Some(iterative) = self.iterative.as_ref() {
            let operators = &iterative.operators;
            let settings = iterative.settings;
            let coulomb = |x: &[f64], y: &mut [f64]| {
                operators.coulomb(x, y);
                Ok(())
            };
            let forward_system = |x: &[f64], y: &mut [f64]| iterative.system(diagonal, x, y, false);
            let backward_system = |x: &[f64], y: &mut [f64]| iterative.system(diagonal, x, y, true);
            let mut layer = vec![0.0; n];
            operators.layer(potential, &mut layer, false)?;
            let right: Vec<f64> = potential
                .iter()
                .zip(&layer)
                .map(|(v, m)| 2.0 * PI * v - m)
                .collect();
            let (mut y, ..) = krylov::gmres(
                ctx,
                &forward_system,
                &iterative.system_inverse,
                &right,
                settings,
            )?;
            for value in &mut y {
                *value = -*value;
            }
            let (u, ..) = krylov::conjugate_gradient(
                ctx,
                &coulomb,
                &iterative.coulomb_inverse,
                &y,
                settings,
            )?;
            let (a, ..) = krylov::conjugate_gradient(
                ctx,
                &coulomb,
                &iterative.coulomb_inverse,
                potential,
                settings,
            )?;
            let (b, ..) = krylov::gmres(
                ctx,
                &backward_system,
                &iterative.system_inverse,
                &a,
                settings,
            )?;
            let w = potential.iter().zip(&y).map(|(v, y)| v + y).collect();
            return Ok(Adjoint { a, u, b, w });
        }
        let _scratch = Held::new(ctx, bytes_of(3 * n, n)?)?;
        let mut layer = double_layer(ctx, &self.cavity)?;
        if self.self_field {
            for i in 0..n {
                layer[i * n + i] = self_field_diagonal(&self.cavity, i);
            }
        }
        let mut system: Vec<f64> = layer.iter().map(|v| -v).collect();
        for i in 0..n {
            system[i * n + i] += diagonal;
        }
        let right: Vec<f64> = (0..n)
            .map(|i| {
                let row = &layer[i * n..(i + 1) * n];
                2.0 * PI * potential[i] - row.iter().zip(potential).map(|(m, v)| m * v).sum::<f64>()
            })
            .collect();
        drop(layer);
        let lu = Lu::factor(ctx, system, n)?;
        let coulomb = Cholesky::factor(ctx, coulomb_matrix(ctx, &self.cavity)?, n)?;
        let mut y = right;
        lu.solve(&mut y);
        for value in &mut y {
            *value = -*value;
        }
        let mut u = y.clone();
        coulomb.solve(&mut u);
        let mut a = potential.to_vec();
        coulomb.solve(&mut a);
        let mut b = a.clone();
        lu.solve_transposed(&mut b);
        let w = potential.iter().zip(&y).map(|(v, y)| v + y).collect();
        Ok(Adjoint { a, u, b, w })
    }

    /// Add the explicit derivative of `½ Vᵀ ½(Q + Qᵀ) V` with respect to the
    /// cavity's sphere centres, at fixed `V`, to `out` (one row per sphere).
    ///
    /// With `Λ = 2π(ε+1)/(ε−1) I − D A`, `R = 2π I − D A` and
    /// `Q = −S⁻¹ Λ⁻¹ R`, only the surface matrices move:
    ///
    /// ```text
    /// Vᵀ ∂Q V = −aᵀ ∂S u + bᵀ ∂(D A) w
    /// ```
    ///
    /// with the vectors of `Adjoint`, because `∂Λ = ∂R = −∂(D A)` and
    /// `Vᵀ Q V` is the symmetrised form's value. `∂S` is C-PCM's: element
    /// separations off the diagonal, switching functions on it. `∂(D A)_ij`,
    /// `i ≠ j`, moves with the separation `r_i − r_j` through the smeared
    /// kernel's slope and curvature and with the area `a_j` through `F_j`;
    /// the diagonal is the row-sum identity's, so it contributes
    /// `−Σ_j ∂(D A)_ij` to row `i` and the contraction becomes
    /// `Σ_{i≠j} b_i (w_j − w_i) ∂(D A)_ij`. Normals are fixed: elements move
    /// rigidly with their spheres.
    ///
    /// The potential's own derivative, `Σ_k q_k ∂V_k`, is not here; the
    /// caller adds it with the symmetrised charges.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] for a malformed potential or a solve that
    /// does not converge, and [`QError::Cancelled`].
    pub(crate) fn response_gradient(
        &self,
        ctx: &Ctx,
        potential: &[f64],
        out: &mut [[f64; 3]],
    ) -> Result<()> {
        let n = self.cavity.len();
        if potential.len() != n || potential.iter().any(|v| !v.is_finite()) {
            return Err(QError::Numeric {
                operation: "ief::response_gradient".into(),
                message: format!("the solute potential must be {n} finite values"),
            });
        }
        if self.is_vacuum() {
            return Ok(());
        }
        let adjoint = self.adjoint(ctx, potential)?;
        surface_response_gradient(ctx, &self.cavity, &adjoint, self.self_field, out)
    }
}

/// Elements per parallel task of the surface contraction: a fixed partition,
/// so the per-task sums fold in the same order at any thread count.
const CONTRACTION_CHUNK: usize = 64;

/// `½(−aᵀ ∂S u + bᵀ ∂(D A) w)`, added to `out` by sphere.
fn surface_response_gradient(
    ctx: &Ctx,
    cavity: &Cavity,
    adjoint: &Adjoint,
    self_field: bool,
    out: &mut [[f64; 3]],
) -> Result<()> {
    // With the row-sum diagonal, (D A)_ii = −2π − Σ_j (D A)_ij moves with
    // every off-diagonal entry of its row, which turns b_i w_j into
    // b_i (w_j − w_i); with the self-field diagonal it moves only with a_i.
    let own = |value: f64| if self_field { 0.0 } else { value };
    let n = cavity.len();
    let spheres = cavity.spheres().len();
    if out.len() != spheres {
        return Err(QError::Internal {
            location: "ief::surface_response_gradient".into(),
            message: format!("{} gradient rows for {spheres} spheres", out.len()),
        });
    }
    let (positions, normals, areas, exponents, switches, owners) = (
        cavity.positions(),
        cavity.normals(),
        cavity.areas(),
        cavity.exponents(),
        cavity.switches(),
        cavity.owners(),
    );
    let Adjoint { a, u, b, w } = adjoint;
    let chunks = n.div_ceil(CONTRACTION_CHUNK);
    let partial: Vec<Vec<[f64; 3]>> = (0..chunks)
        .into_par_iter()
        .map(|chunk| -> Result<Vec<[f64; 3]>> {
            ctx.check_cancelled()?;
            let mut acc = vec![[0.0; 3]; spheres];
            let mut credit = |sphere: usize, scale: f64, vector: [f64; 3]| {
                for axis in 0..3 {
                    acc[sphere][axis] += scale * vector[axis];
                }
            };
            let end = ((chunk + 1) * CONTRACTION_CHUNK).min(n);
            for t in (chunk * CONTRACTION_CHUNK)..end {
                // Row t: the separation terms of S and of D A.
                let i = t;
                let mut column_switch = 0.0;
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let delta = [
                        positions[i][0] - positions[j][0],
                        positions[i][1] - positions[j][1],
                        positions[i][2] - positions[j][2],
                    ];
                    let distance =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let kappa = exponents[i] * exponents[j]
                        / (exponents[i] * exponents[i] + exponents[j] * exponents[j]).sqrt();
                    let slope = smeared_coulomb_slope(kappa, distance);
                    if owners[i] != owners[j] {
                        // −½ a_i u_j ∂S_ij over ordered pairs.
                        let s = -0.5 * a[i] * u[j] * slope;
                        // ½ b_i (w_j − w_i) ∂(D A)_ij through the separation.
                        let c = 0.5 * b[i] * (w[j] - own(w[i]));
                        let projection = normals[j][0] * delta[0]
                            + normals[j][1] * delta[1]
                            + normals[j][2] * delta[2];
                        let curvature = smeared_coulomb_curvature(kappa, distance);
                        let radial = s - c * areas[j] * curvature * projection;
                        let along = -c * areas[j] * slope;
                        let vector = [
                            radial * delta[0] + along * normals[j][0],
                            radial * delta[1] + along * normals[j][1],
                            radial * delta[2] + along * normals[j][2],
                        ];
                        credit(owners[i], 1.0, vector);
                        credit(owners[j], -1.0, vector);
                    }
                    // Column t of D A through a_t = w ρ² F_t: (D A)_jt / F_t.
                    let (k, l) = (j, t);
                    let back = [
                        positions[k][0] - positions[l][0],
                        positions[k][1] - positions[l][1],
                        positions[k][2] - positions[l][2],
                    ];
                    let projection =
                        normals[l][0] * back[0] + normals[l][1] * back[1] + normals[l][2] * back[2];
                    let entry = -slope * projection * areas[l];
                    column_switch += 0.5 * b[k] * (w[l] - own(w[k])) * entry / switches[l];
                }
                // S_tt = ζ_t √(2/π)/F_t: −½ a_t u_t ∂S_tt = ½ a_t u_t S_tt ∂F_t/F_t.
                let diagonal = exponents[t] * (2.0 / PI).sqrt() / switches[t];
                let mut scale = 0.5 * a[t] * u[t] * diagonal / switches[t] + column_switch;
                if self_field {
                    // (D A)_tt ∝ a_t ∝ F_t.
                    scale += 0.5 * b[t] * w[t] * self_field_diagonal(cavity, t) / switches[t];
                }
                for (sphere, vector) in cavity.switch_gradient(t) {
                    credit(owners[t], scale, vector);
                    credit(sphere, -scale, vector);
                }
            }
            Ok(acc)
        })
        .collect::<Result<_>>()?;
    for acc in partial {
        for (row, value) in out.iter_mut().zip(acc) {
            for axis in 0..3 {
                row[axis] += value[axis];
            }
        }
    }
    Ok(())
}

/// Solve the IEF-PCM continuum for point charges, with no quantum mechanics:
/// the path the closed-form validation runs through, as
/// [`crate::cpcm::classical`] is for C-PCM.
///
/// # Errors
/// As [`crate::cpcm::classical`].
pub fn classical(
    ctx: &Ctx,
    field: &IefField,
    solute: &[SoluteCharge],
) -> Result<ClassicalSolvation> {
    ctx.check_cancelled()?;
    validate_solute(solute)?;
    let potential = solute_potential(field.cavity.positions(), solute)?;
    let charges = field.charges(&potential)?;
    let energy = 0.5
        * charges
            .iter()
            .zip(&potential)
            .map(|(q, v)| q * v)
            .sum::<f64>();
    Ok(ClassicalSolvation {
        energy,
        surface_charge: charges.iter().sum(),
        solute_charge: solute.iter().map(|c| c.charge).sum(),
        charges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::{self, Sphere};

    fn two_spheres() -> Cavity {
        cavity::from_spheres(
            &Ctx::new(),
            &[
                Sphere {
                    centre: [0.0; 3],
                    radius: 2.5,
                },
                Sphere {
                    centre: [0.0, 0.7, 2.6],
                    radius: 2.0,
                },
            ],
            3,
        )
        .unwrap()
    }

    #[test]
    fn the_kernel_curvature_is_the_derivative_of_its_slope_on_every_branch() {
        let kappa = 1.3;
        for r in [
            0.05_f64,
            0.3,
            0.5 / kappa * 0.999,
            0.5 / kappa * 1.001,
            1.0,
            3.0,
            4.6,
            4.62,
            7.0,
        ] {
            let h = 1e-4 * r.max(0.1);
            let f = |x: f64| smeared_coulomb_slope(kappa, x);
            let numerical =
                (8.0 * (f(r + h) - f(r - h)) - (f(r + 2.0 * h) - f(r - 2.0 * h))) / (12.0 * h);
            let analytic = smeared_coulomb_curvature(kappa, r) * r;
            assert!(
                (numerical - analytic).abs() < 1e-8 * analytic.abs().max(1e-3),
                "r = {r}: {numerical:e} vs {analytic:e}"
            );
        }
    }

    /// Point charges at the centres of three overlapping spheres, moving with
    /// them: the response gradient plus the charges' own potential
    /// derivative against central differences of the classical energy, on
    /// the dense and the iterative path.
    #[test]
    fn the_response_gradient_matches_finite_differences_of_a_classical_solute() {
        use crate::krylov::{KrylovSettings, Solver};
        // Tight: a difference quotient at h = 1e-4 amplifies the solve's
        // energy error by 1e4.
        let krylov = Solver::Krylov(KrylovSettings {
            tolerance: 1e-13,
            ..KrylovSettings::default()
        });
        let centres = [[0.0, 0.0, 0.0], [0.4, 0.9, 2.7], [-2.0, 0.3, -1.3]];
        let radii = [2.6, 2.1, 2.0];
        let values = [0.6, -0.9, 0.35];
        let build = |centres: &[[f64; 3]; 3], options: Options| {
            let spheres: Vec<Sphere> = centres
                .iter()
                .zip(radii)
                .map(|(c, r)| Sphere {
                    centre: *c,
                    radius: r,
                })
                .collect();
            let cavity = cavity::from_spheres(&Ctx::new(), &spheres, 2).unwrap();
            IefField::with_options(&Ctx::new(), cavity, 6.0, options).unwrap()
        };
        let solute = |centres: &[[f64; 3]; 3]| -> Vec<SoluteCharge> {
            centres
                .iter()
                .zip(values)
                .map(|(c, q)| SoluteCharge {
                    position: *c,
                    charge: q,
                })
                .collect()
        };
        let mut cases = Vec::new();
        for solver in [Solver::Dense, krylov] {
            for diagonal in [Diagonal::RowSum, Diagonal::SelfField] {
                cases.push(Options { solver, diagonal });
            }
        }
        for options in cases {
            let field = build(&centres, options);
            let cavity = field.cavity();
            let charges = solute(&centres);
            let potential = solute_potential(cavity.positions(), &charges).unwrap();
            let q = field.charges(&potential).unwrap();
            let mut analytic = vec![[0.0; 3]; 3];
            for ((position, owner), qk) in cavity.positions().iter().zip(cavity.owners()).zip(&q) {
                for (atom, charge) in charges.iter().enumerate() {
                    let d = [
                        position[0] - charge.position[0],
                        position[1] - charge.position[1],
                        position[2] - charge.position[2],
                    ];
                    let r3 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).powf(1.5);
                    for axis in 0..3 {
                        let g = qk * charge.charge * d[axis] / r3;
                        analytic[atom][axis] += g;
                        analytic[*owner][axis] -= g;
                    }
                }
            }
            field
                .response_gradient(&Ctx::new(), &potential, &mut analytic)
                .unwrap();
            let h = 1e-4;
            for atom in 0..3 {
                for axis in 0..3 {
                    let energy = |sign: f64| {
                        let mut moved = centres;
                        moved[atom][axis] += sign * h;
                        classical(&Ctx::new(), &build(&moved, options), &solute(&moved))
                            .unwrap()
                            .energy
                    };
                    let numerical = (energy(1.0) - energy(-1.0)) / (2.0 * h);
                    assert!(
                        (numerical - analytic[atom][axis]).abs() < 1e-8,
                        "{options:?} atom {atom} axis {axis}: {} vs {numerical}",
                        analytic[atom][axis]
                    );
                }
            }
        }
    }

    /// The sum-rule breakdown on an SMD cavity with buried spheres: acetate
    /// on its Coulomb radii (Å: C 1.85, O 1.52, H 1.20) at 92 points per
    /// sphere. Elements faded inside a neighbour have an interior row sum,
    /// so the row-sum diagonal approaches +2π and the IEF matrix's diagonal
    /// `2π(ε+1)/(ε−1) − (D A)_ii` collapses; the self-field diagonal keeps
    /// it at least the constant.
    #[test]
    fn the_self_field_diagonal_keeps_the_iefpcm_diagonal_away_from_zero() {
        let angstrom = 1.0 / 0.529_177_210_903;
        let atoms = [
            ([0.0, 0.0, 0.0], 1.85),
            ([1.53, 0.0, 0.0], 1.85),
            ([2.15, 1.10, 0.0], 1.52),
            ([2.15, -1.10, 0.0], 1.52),
            ([-0.38, 1.02, 0.10], 1.20),
            ([-0.36, -0.50, 0.89], 1.20),
            ([-0.37, -0.53, -0.87], 1.20),
        ];
        let spheres: Vec<Sphere> = atoms
            .iter()
            .map(|(c, r)| Sphere {
                centre: c.map(|x| x * angstrom),
                radius: r * angstrom,
            })
            .collect();
        let cavity = cavity::from_spheres(&Ctx::new(), &spheres, 3).unwrap();
        let n = cavity.len();
        let layer = double_layer(&Ctx::new(), &cavity).unwrap();
        let epsilon = 78.36;
        let constant = 2.0 * PI * (epsilon + 1.0) / (epsilon - 1.0);
        let row_sum = (0..n)
            .map(|i| constant - layer[i * n + i])
            .fold(f64::INFINITY, f64::min);
        let self_field = (0..n)
            .map(|i| constant - self_field_diagonal(&cavity, i))
            .fold(f64::INFINITY, f64::min);
        println!(
            "acetate, {n} elements: smallest IEF diagonal {row_sum:.3} (row sum), \
             {self_field:.3} (self field), against 2π(ε+1)/(ε−1) = {constant:.3}"
        );
        assert!(row_sum < 0.1 * constant);
        assert!(self_field >= constant);
    }

    #[test]
    fn every_row_of_the_double_layer_sums_to_minus_two_pi() {
        let cavity = two_spheres();
        let layer = double_layer(&Ctx::new(), &cavity).unwrap();
        let n = cavity.len();
        for row in layer.chunks_exact(n) {
            let sum: f64 = row.iter().sum();
            assert!((sum + 2.0 * PI).abs() < 1e-11, "{sum}");
        }
    }

    #[test]
    fn the_response_is_symmetric_and_vacuum_is_empty() {
        let ctx = Ctx::new();
        let field = IefField::new(&ctx, two_spheres(), 4.0).unwrap();
        let n = field.cavity().len();
        for i in 0..n {
            for j in 0..i {
                assert_eq!(
                    field.response[i * n + j].to_bits(),
                    field.response[j * n + i].to_bits()
                );
            }
        }
        let vacuum = IefField::new(&ctx, two_spheres(), 1.0).unwrap();
        assert!(vacuum.is_vacuum());
        assert!(
            vacuum
                .charges(&vec![1.0; n])
                .unwrap()
                .iter()
                .all(|q| *q == 0.0)
        );
        assert_eq!(field.charges(&[1.0]).unwrap_err().code(), "NUMERIC");
        for bad in [0.5, f64::NAN, f64::INFINITY] {
            assert_eq!(
                IefField::new(&ctx, two_spheres(), bad).unwrap_err().code(),
                "INVALID_INPUT"
            );
        }
    }
}
