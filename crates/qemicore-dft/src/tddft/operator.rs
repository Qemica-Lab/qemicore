//! `A + B` and `A − B` applied to trial vectors, never formed.
//!
//! For a trial vector `κ` the first-order density of one spin is
//! `D = C_v κ C_oᵀ + C_o κᵀ C_vᵀ`, and with `J`, `K` the provider's Coulomb and
//! exchange contractions of a density and `c_x` the exchange fraction:
//!
//! ```text
//! singlet  (A+B)κ = Δε∘κ + C_vᵀ [ 2 J(D) − c_x K(D) + δV_α(D,  D) ] C_o
//! triplet  (A+B)κ = Δε∘κ + C_vᵀ [        − c_x K(D) + δV_α(D, −D) ] C_o
//! either   (A−B)κ = Δε∘κ − c_x C_vᵀ K(C_v κ C_oᵀ − C_o κᵀ C_vᵀ) C_o
//! ```
//!
//! `δV_α(d_α, d_β)` is the alpha potential's response to a pair of spin-density
//! changes, from [`qemicore_scf::fock::FockResponse::response`]; equal changes
//! give `f_αα + f_αβ` and opposite ones `f_αα − f_αβ`. The antisymmetric
//! density of `A − B` carries no Coulomb term and no semilocal kernel, so for
//! a pure functional `A − B` is the diagonal of orbital-energy differences and
//! costs nothing.
//!
//! A reference that carries an environment
//! ([`super::Reference::with_environment`]) adds `C_vᵀ δV_env(D, D) C_o` to
//! the singlet `(A+B)κ` only: a continuum's reaction field sees the total
//! density, which a triplet or an antisymmetric trial density does not move.
//!
//! These are the operators the SCF crate's second-order code applies:
//! `(A+B)` is a quarter of [`qemicore_scf::soscf::Rhf`]'s Hessian (singlet) or
//! half of [`qemicore_scf::soscf::RhfTriplet`]'s (triplet) plus the kernel, and
//! `(A−B)` a quarter of [`qemicore_scf::soscf::RhfComplex`]'s. They are built
//! here on the same [`qemicore_tensor::mean_field::TwoElectron`] contractions,
//! not by calling those types, for two reasons: the triplet and complex
//! Hessians there are fixed at full exchange, and the singlet one builds an
//! exchange matrix it then scales by zero for a pure functional. A test holds
//! the two to each other for Hartree–Fock.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::dense::Matrix;

use super::{Reference, Spin};

/// The response operators of one reference in one spin symmetry.
#[derive(Debug, Clone, Copy)]
pub struct Operator<'r, 'a> {
    reference: &'r Reference<'a>,
    spin: Spin,
}

fn scaled(matrix: &Matrix<f64>, factor: f64) -> Result<Matrix<f64>> {
    Matrix::zeros(matrix.rows(), matrix.cols()).axpy(factor, matrix)
}

impl<'r, 'a> Operator<'r, 'a> {
    /// The operators of `reference` for `spin` excitations.
    #[must_use]
    pub fn new(reference: &'r Reference<'a>, spin: Spin) -> Self {
        Self { reference, spin }
    }

    /// The reference.
    #[must_use]
    pub fn reference(&self) -> &'r Reference<'a> {
        self.reference
    }

    /// The spin symmetry.
    #[must_use]
    pub fn spin(&self) -> Spin {
        self.spin
    }

    fn checked(&self, amplitudes: &[f64]) -> Result<()> {
        if amplitudes.len() != self.reference.dimension()
            || amplitudes.iter().any(|x| !x.is_finite())
        {
            return Err(QError::InvalidInput {
                field: "tddft.operator.amplitudes".into(),
                message: "a finite vector with one entry per occupied-virtual pair is required"
                    .into(),
            });
        }
        Ok(())
    }

    fn with_differences(&self, mut coupling: Vec<f64>, amplitudes: &[f64]) -> Vec<f64> {
        for ((out, x), d) in coupling
            .iter_mut()
            .zip(amplitudes)
            .zip(self.reference.differences())
        {
            *out += d * x;
        }
        coupling
    }

    /// `(A + B) κ`.
    ///
    /// # Errors
    /// Refuses a malformed vector; propagates the provider's and the kernel's
    /// failures — including an unsupported functional kernel — and
    /// cancellation, and refuses a malformed or nonfinite kernel response.
    pub fn plus(&self, ctx: &Ctx, amplitudes: &[f64]) -> Result<Vec<f64>> {
        self.checked(amplitudes)?;
        ctx.check_cancelled()?;
        let reference = self.reference;
        let n = reference.functions();
        let left = reference.lift(amplitudes)?;
        let density = left.axpy(1.0, &left.transpose())?;
        let exchange = reference.exact_exchange();
        let interaction = reference.interaction();
        let mut ao = match (self.spin, reference.has_exchange()) {
            (Spin::Singlet, true) => {
                let (j, k) = interaction.build_jk(ctx, &density)?;
                scaled(&j, 2.0)?.axpy(-exchange, &k)?
            }
            (Spin::Singlet, false) => scaled(&interaction.build_j(ctx, &density)?, 2.0)?,
            (Spin::Triplet, true) => scaled(
                &interaction.build_exchange_general(ctx, &density)?,
                -exchange,
            )?,
            (Spin::Triplet, false) => Matrix::zeros(n, n),
        };
        if let Some(kernel) = reference.kernel() {
            let half = reference.half_density();
            let opposite;
            let beta = match self.spin {
                Spin::Singlet => &density,
                Spin::Triplet => {
                    opposite = scaled(&density, -1.0)?;
                    &opposite
                }
            };
            let response = kernel.response(ctx, [half, half], [&density, beta])?;
            let potential = response.alpha();
            if potential.rows() != n || potential.cols() != n || !potential.all_finite() {
                return Err(QError::Numeric {
                    operation: "tddft/operator".into(),
                    message: "the kernel returned a malformed or nonfinite AO matrix".into(),
                });
            }
            ao = ao.axpy(1.0, potential)?;
        }
        if let (Some(environment), Spin::Singlet) = (reference.environment(), self.spin) {
            // The total transition density is 2D; one spin's D in each channel.
            let half = reference.half_density();
            let response = environment.response(ctx, [half, half], [&density, &density])?;
            let potential = response.alpha();
            if potential.rows() != n || potential.cols() != n || !potential.all_finite() {
                return Err(QError::Numeric {
                    operation: "tddft/operator".into(),
                    message: "the environment returned a malformed or nonfinite AO matrix".into(),
                });
            }
            // An exact zero (a continuum at ε = 1) is skipped, so the
            // product is the environment-free one to the bit.
            if potential.max_abs() != 0.0 {
                ao = ao.axpy(1.0, potential)?;
            }
        }
        let coupling = reference.project(&ao)?;
        ctx.check_cancelled()?;
        Ok(self.with_differences(coupling, amplitudes))
    }

    /// `(A − B) κ`. For a pure functional this is `Δε∘κ` and builds nothing.
    ///
    /// # Errors
    /// As [`Self::plus`], without the kernel.
    pub fn minus(&self, ctx: &Ctx, amplitudes: &[f64]) -> Result<Vec<f64>> {
        self.checked(amplitudes)?;
        ctx.check_cancelled()?;
        let reference = self.reference;
        if !reference.has_exchange() {
            return Ok(self.with_differences(vec![0.0; amplitudes.len()], amplitudes));
        }
        let left = reference.lift(amplitudes)?;
        let density = left.axpy(-1.0, &left.transpose())?;
        let exchange = reference
            .interaction()
            .build_exchange_antisymmetric(ctx, &density)?;
        let coupling = reference.project(&scaled(&exchange, -reference.exact_exchange())?)?;
        ctx.check_cancelled()?;
        Ok(self.with_differences(coupling, amplitudes))
    }

    /// The Tamm–Dancoff product `A κ = ½[(A+B)κ + (A−B)κ]`.
    ///
    /// # Errors
    /// As [`Self::plus`].
    pub fn tamm_dancoff(&self, ctx: &Ctx, amplitudes: &[f64]) -> Result<Vec<f64>> {
        let plus = self.plus(ctx, amplitudes)?;
        let minus = self.minus(ctx, amplitudes)?;
        Ok(plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| 0.5 * (p + m))
            .collect())
    }
}
