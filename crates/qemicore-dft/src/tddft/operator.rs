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
//! # One density a vector, one traversal a batch
//!
//! Every product above is made of two matrices of the unsymmetrized
//! transition density `P = C_v κ C_oᵀ`: for real integrals `J(D) = 2 J(P)`
//! and `K(Pᵀ) = K(P)ᵀ`, so `K(D) = K(P) + K(P)ᵀ` and the antisymmetric
//! density's `K(P − Pᵀ) = K(P) − K(P)ᵀ`. `(A+B)κ`, `(A−B)κ` and the
//! Tamm–Dancoff `Aκ = Δε∘κ + C_vᵀ[2 J(P) − c_x K(P) + ½ δV] C_o` therefore
//! all come from `J(P)` and `K(P)` — one density where the two products took
//! a symmetric and an antisymmetric one. A provider that can contract many
//! densities in one traversal of its integrals
//! ([`qemicore_tensor::mean_field::TwoElectron::build_general_many`], the
//! integral-direct one) is handed every vector of a call at once; the others
//! are asked for `J(D)` and `K(P)` a vector at a time. A call is cut into
//! batches by the memory at hand, and no number depends on the cut: each
//! vector's image is what it would be alone.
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

/// Which images a call returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wanted {
    /// `(A + B) κ`.
    Plus,
    /// `(A − B) κ`.
    Minus,
    /// Both of them.
    Both,
    /// `A κ`, in the `plus` list.
    TammDancoff,
}

impl Wanted {
    /// Whether the symmetric-density terms — Coulomb, kernel, environment —
    /// enter: everything but `A − B` alone.
    fn symmetric_terms(self) -> bool {
        self != Self::Minus
    }
}

/// The images of a batch, in the batch's order; a list that was not asked
/// for is empty.
#[derive(Debug, Default)]
struct Images {
    plus: Vec<Vec<f64>>,
    minus: Vec<Vec<f64>>,
}

/// AO-square matrices one vector of a batch holds while the batch is
/// contracted: its transition density and the provider's `J` and `K`.
const HELD_PER_VECTOR: u64 = 3;

/// AO-square matrices one vector's assembly holds beyond those: the
/// symmetrized density, a kernel response and the two sums.
const ASSEMBLY: u64 = 4;

/// AO-square matrices [`super::workspace_bytes`] already holds for one
/// operator application.
const RESERVED: u64 = 12;

fn scaled(matrix: &Matrix<f64>, factor: f64) -> Result<Matrix<f64>> {
    Matrix::zeros(matrix.rows(), matrix.cols()).axpy(factor, matrix)
}

fn malformed(what: &str) -> QError {
    QError::Numeric {
        operation: "tddft/operator".into(),
        message: format!("the {what} returned a malformed or nonfinite AO matrix"),
    }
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

    /// Vectors of `pending` contracted together: as many as the budget holds
    /// beyond what the solve reserved for one application, one at the least.
    fn batch(&self, ctx: &Ctx, pending: usize) -> usize {
        let n = self.reference.functions() as u64;
        let matrix = n.saturating_mul(n).saturating_mul(size_of::<f64>() as u64);
        (2..=pending)
            .rev()
            .find(|&k| {
                let held = (k as u64)
                    .saturating_mul(HELD_PER_VECTOR)
                    .saturating_add(ASSEMBLY)
                    .saturating_sub(RESERVED);
                ctx.memory().check(held.saturating_mul(matrix)).is_ok()
            })
            .unwrap_or(1)
    }

    /// `J(D)` and `K(P)` of each transition density `P`, `D = P + Pᵀ`; a
    /// matrix that is not wanted is `None`.
    #[allow(clippy::type_complexity)]
    fn contractions(
        &self,
        ctx: &Ctx,
        lifted: &[Matrix<f64>],
        coulomb: bool,
        exchange: bool,
    ) -> Result<Vec<(Option<Matrix<f64>>, Option<Matrix<f64>>)>> {
        if !coulomb && !exchange {
            return Ok(lifted.iter().map(|_| (None, None)).collect());
        }
        let interaction = self.reference.interaction();
        let densities: Vec<&Matrix<f64>> = lifted.iter().collect();
        if let Some(pairs) = interaction.build_general_many(ctx, &densities, coulomb, exchange)? {
            if pairs.len() != lifted.len() {
                return Err(malformed("two-electron provider"));
            }
            return pairs
                .into_iter()
                .map(|(j, k)| {
                    // J(D) = J(P) + J(Pᵀ) = 2 J(P).
                    let j = coulomb.then(|| scaled(&j, 2.0)).transpose()?;
                    Ok((j, exchange.then_some(k)))
                })
                .collect();
        }
        lifted
            .iter()
            .map(|left| {
                let j = if coulomb {
                    let density = left.axpy(1.0, &left.transpose())?;
                    Some(interaction.build_j(ctx, &density)?)
                } else {
                    None
                };
                let k = if exchange {
                    Some(interaction.build_exchange_general(ctx, left)?)
                } else {
                    None
                };
                Ok((j, k))
            })
            .collect()
    }

    /// The kernel's and the environment's responses to one symmetrized
    /// transition density, summed; `None` when neither applies.
    fn semilocal(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Option<Matrix<f64>>> {
        let reference = self.reference;
        let n = reference.functions();
        let fits = |m: &Matrix<f64>| m.rows() == n && m.cols() == n && m.all_finite();
        let mut total: Option<Matrix<f64>> = None;
        if let Some(kernel) = reference.kernel() {
            let half = reference.half_density();
            let opposite;
            let beta = match self.spin {
                Spin::Singlet => density,
                Spin::Triplet => {
                    opposite = scaled(density, -1.0)?;
                    &opposite
                }
            };
            let response = kernel.response(ctx, [half, half], [density, beta])?;
            let potential = response.alpha();
            if !fits(potential) {
                return Err(malformed("kernel"));
            }
            total = Some(potential.clone());
        }
        if let (Some(environment), Spin::Singlet) = (reference.environment(), self.spin) {
            // The total transition density is 2D; one spin's D in each channel.
            let half = reference.half_density();
            let response = environment.response(ctx, [half, half], [density, density])?;
            let potential = response.alpha();
            if !fits(potential) {
                return Err(malformed("environment"));
            }
            // An exact zero (a continuum at ε = 1) is skipped, so the
            // product is the environment-free one to the bit.
            if potential.max_abs() != 0.0 {
                total = Some(match total {
                    Some(sum) => sum.axpy(1.0, potential)?,
                    None => potential.clone(),
                });
            }
        }
        Ok(total)
    }

    /// The images of `vectors`, each what it would be alone.
    fn images(&self, ctx: &Ctx, vectors: &[&[f64]], wanted: Wanted) -> Result<Images> {
        for amplitudes in vectors {
            self.checked(amplitudes)?;
        }
        ctx.check_cancelled()?;
        let reference = self.reference;
        let n = reference.functions();
        let fraction = reference.exact_exchange();
        let exchange = reference.has_exchange();
        let coulomb = wanted.symmetric_terms() && self.spin == Spin::Singlet;
        let semilocal = wanted.symmetric_terms()
            && (reference.kernel().is_some() || reference.environment().is_some());
        let mut images = Images::default();
        if !coulomb && !exchange && !semilocal {
            // Nothing couples the pairs: the diagonal of orbital-energy
            // differences, for `A − B` of a pure functional and for a
            // triplet with neither exchange nor kernel.
            let diagonal = |amplitudes: &&[f64]| {
                self.with_differences(vec![0.0; amplitudes.len()], amplitudes)
            };
            if wanted != Wanted::Minus {
                images.plus = vectors.iter().map(diagonal).collect();
            }
            if matches!(wanted, Wanted::Minus | Wanted::Both) {
                images.minus = vectors.iter().map(diagonal).collect();
            }
            return Ok(images);
        }
        let mut rest = vectors;
        while !rest.is_empty() {
            let (batch, later) = rest.split_at(self.batch(ctx, rest.len()));
            rest = later;
            let lifted = batch
                .iter()
                .map(|amplitudes| reference.lift(amplitudes))
                .collect::<Result<Vec<_>>>()?;
            let contracted = self.contractions(ctx, &lifted, coulomb, exchange)?;
            for ((amplitudes, left), (j, k)) in batch.iter().zip(&lifted).zip(contracted) {
                ctx.check_cancelled()?;
                // What the symmetric density D = P + Pᵀ couples through:
                // 2 J(D) for a singlet, and the kernel and the environment.
                let mut symmetric = match &j {
                    Some(j) => scaled(j, 2.0)?,
                    None => Matrix::zeros(n, n),
                };
                if semilocal {
                    let density = left.axpy(1.0, &left.transpose())?;
                    if let Some(potential) = self.semilocal(ctx, &density)? {
                        symmetric = symmetric.axpy(1.0, &potential)?;
                    }
                }
                let transposed = k.as_ref().map(Matrix::transpose);
                if matches!(wanted, Wanted::Plus | Wanted::Both) {
                    // −c_x K(D) = −c_x [K(P) + K(P)ᵀ].
                    let mut ao = symmetric.clone();
                    if let (Some(k), Some(kt)) = (&k, &transposed) {
                        ao = ao.axpy(-fraction, k)?.axpy(-fraction, kt)?;
                    }
                    images
                        .plus
                        .push(self.with_differences(reference.project(&ao)?, amplitudes));
                }
                if matches!(wanted, Wanted::Minus | Wanted::Both) {
                    // −c_x K(P − Pᵀ) = −c_x [K(P) − K(P)ᵀ].
                    let ao = match (&k, &transposed) {
                        (Some(k), Some(kt)) => scaled(k, -fraction)?.axpy(fraction, kt)?,
                        _ => Matrix::zeros(n, n),
                    };
                    images
                        .minus
                        .push(self.with_differences(reference.project(&ao)?, amplitudes));
                }
                if wanted == Wanted::TammDancoff {
                    // ½[(A+B) + (A−B)]: half the symmetric terms, K(P) whole.
                    let mut ao = scaled(&symmetric, 0.5)?;
                    if let Some(k) = &k {
                        ao = ao.axpy(-fraction, k)?;
                    }
                    images
                        .plus
                        .push(self.with_differences(reference.project(&ao)?, amplitudes));
                }
            }
        }
        ctx.check_cancelled()?;
        Ok(images)
    }

    fn slices(vectors: &[Vec<f64>]) -> Vec<&[f64]> {
        vectors.iter().map(Vec::as_slice).collect()
    }

    fn single(mut images: Vec<Vec<f64>>) -> Result<Vec<f64>> {
        images.pop().ok_or_else(|| QError::Internal {
            location: "tddft.operator".into(),
            message: "a product of one vector returned no image".into(),
        })
    }

    /// `(A + B) κ`.
    ///
    /// # Errors
    /// Refuses a malformed vector; propagates the provider's and the kernel's
    /// failures — including an unsupported functional kernel — and
    /// cancellation, and refuses a malformed or nonfinite kernel response.
    pub fn plus(&self, ctx: &Ctx, amplitudes: &[f64]) -> Result<Vec<f64>> {
        Self::single(self.images(ctx, &[amplitudes], Wanted::Plus)?.plus)
    }

    /// `(A − B) κ`. For a pure functional this is `Δε∘κ` and builds nothing.
    ///
    /// # Errors
    /// As [`Self::plus`], without the kernel.
    pub fn minus(&self, ctx: &Ctx, amplitudes: &[f64]) -> Result<Vec<f64>> {
        Self::single(self.images(ctx, &[amplitudes], Wanted::Minus)?.minus)
    }

    /// The Tamm–Dancoff product `A κ = ½[(A+B)κ + (A−B)κ]`.
    ///
    /// # Errors
    /// As [`Self::plus`].
    pub fn tamm_dancoff(&self, ctx: &Ctx, amplitudes: &[f64]) -> Result<Vec<f64>> {
        Self::single(self.images(ctx, &[amplitudes], Wanted::TammDancoff)?.plus)
    }

    /// `(A + B) κ` of every vector, in order.
    ///
    /// # Errors
    /// As [`Self::plus`].
    pub fn plus_many(&self, ctx: &Ctx, vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        Ok(self.images(ctx, &Self::slices(vectors), Wanted::Plus)?.plus)
    }

    /// `(A − B) κ` of every vector, in order.
    ///
    /// # Errors
    /// As [`Self::minus`].
    pub fn minus_many(&self, ctx: &Ctx, vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        Ok(self
            .images(ctx, &Self::slices(vectors), Wanted::Minus)?
            .minus)
    }

    /// `(A + B) κ` and `(A − B) κ` of every vector, in order: the two lists
    /// of the paired solve, from one contraction of each vector.
    ///
    /// # Errors
    /// As [`Self::plus`].
    #[allow(clippy::type_complexity)]
    pub fn both_many(
        &self,
        ctx: &Ctx,
        vectors: &[Vec<f64>],
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        let images = self.images(ctx, &Self::slices(vectors), Wanted::Both)?;
        Ok((images.plus, images.minus))
    }

    /// `A κ` of every vector, in order.
    ///
    /// # Errors
    /// As [`Self::plus`].
    pub fn tamm_dancoff_many(&self, ctx: &Ctx, vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        Ok(self
            .images(ctx, &Self::slices(vectors), Wanted::TammDancoff)?
            .plus)
    }
}
