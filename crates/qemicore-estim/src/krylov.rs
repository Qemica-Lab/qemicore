//! Quantum Krylov subspace diagonalisation.
//!
//! # The method
//!
//! Rayleigh–Ritz in a subspace built on the quantum computer: the matrices
//! `H_jk = ⟨φ_j|H|φ_k⟩` and `S_jk = ⟨φ_j|φ_k⟩` are measured element by
//! element with Hadamard tests ([`crate::hadamard_test`]) and the generalised
//! eigenproblem `H c = E S c` is solved classically ([`crate::subspace`]).
//! The subspace needs only a *nonzero* overlap with the target state to
//! contain a good approximation to it, which is why the method tolerates an
//! initial state that textbook phase estimation cannot use.
//!
//! Two bases, chosen by the base unitary:
//!
//! **Real time** (`Unitary::Exact` or `Unitary::Trotter`):
//! `|φ_k⟩ = U^k|ψ⟩`, `k = 0..D−1` (Parrish and McMahon 2019; Stair, Huang
//! and Evangelista 2020).
//!
//! - `S_jk = ⟨ψ|U^{k−j}|ψ⟩` is a Toeplitz matrix for any unitary `U`: `D − 1`
//!   distinct elements, each one Hadamard test of depth `k − j`.
//! - `H_jk = Σ_l c_l ⟨U^jψ|P_l|U^kψ⟩`. When `U` commutes with `H` — the
//!   exact evolution — this too depends on `k − j` alone and `D` distinct
//!   elements are measured, each as Hadamard tests of `P_l U^m`. A product
//!   formula does **not** commute with `H`; there every pair `j ≤ k` is
//!   measured by tests of `(U†)^j P_l U^k`, of depth `j + k`, and
//!   [`Output::toeplitz_hamiltonian`] is `false`. Because the projected
//!   operator is still `H` itself, the Ritz value of a product-formula basis
//!   is a Rayleigh quotient of `H`: in exact arithmetic it lies at or above
//!   the lowest eigenvalue, and the formula's error changes the subspace,
//!   not the operator. The reported [`crate::solver::TrotterTerm`] is
//!   therefore a statement about the basis and is not an additive error on
//!   the energy.
//!
//! **Chebyshev** (`Unitary::Walk`): `|φ_k⟩ = T_k(H/λ)|ψ⟩` from the moments
//! `m_k = ⟨ψ|T_k(H/λ)|ψ⟩ = ⟨L,ψ|W^k|L,ψ⟩` of the qubitization walk (Kirby,
//! Motta and Mezzacapo 2023). With `T_a T_b = (T_{a+b} + T_{|a−b|})/2`:
//!
//! ```text
//! S_jk = (m_{j+k} + m_{|j−k|}) / 2
//! H_jk = λ (m_{j+k+1} + m_{|j+k−1|} + m_{|j−k|+1} + m_{||j−k|−1|}) / 4
//! ```
//!
//! so `2D − 1` real moments of depth up to `2D − 1` give both matrices, with
//! no product-formula error. The space is the polynomial Krylov space
//! `span{H^k ψ}`, so in exact arithmetic the Ritz values are those of
//! classical Lanczos.
//!
//! # Noise
//!
//! `z₀ = m₀ = 1` is exact and never measured. Every other element is a
//! sample mean with a standard error; the thresholded solve reports how the
//! answer depends on the cut, and [`Output::sampling_error`] is the
//! first-order bound of [`crate::subspace`] on the standard deviation of the
//! lowest Ritz value. It covers sampling only: how far the Ritz value of a
//! `D`-dimensional subspace lies above the true energy is not bounded by
//! anything this module can compute without the spectrum.
//!
//! Shots: each word of a matrix element is given `shots` per quadrature for
//! an overlap element, and the `shots` of a Hamiltonian element are divided
//! among its Pauli strings in proportion to `|c_l|`, at least one each.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString};
use qemicore_qir::pauli_rotation::real_terms;
use qemicore_tensor::dense::Matrix;

use crate::hadamard_test::{Engine, Meter, Readout, Unitary, Word};
use crate::solver::{Assurance, Overlap, Solution, System};
use crate::subspace::{self, Solved};

/// Largest Krylov dimension.
pub const MAX_DIMENSION: usize = subspace::MAX_DIMENSION;

/// How to build and solve the subspace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// The base unitary; it selects the basis (see the module documentation).
    pub unitary: Unitary,
    /// Number of basis vectors `D`.
    pub dimension: usize,
    /// Analytic matrix elements or sampled ones.
    pub readout: Readout,
    /// Relative threshold on the eigenvalues of the overlap matrix.
    pub threshold: f64,
    /// Seed of the outcome streams; `None` takes the context's seed.
    pub seed: Option<u64>,
}

impl Options {
    /// `dimension` vectors of `unitary`, analytic matrix elements and the
    /// threshold suited to them.
    #[must_use]
    pub const fn new(unitary: Unitary, dimension: usize) -> Self {
        Self {
            unitary,
            dimension,
            readout: Readout::Analytic,
            threshold: subspace::DEFAULT_THRESHOLD,
            seed: None,
        }
    }
}

/// What a Krylov run returns.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The lowest Ritz value in the common solver shape.
    pub solution: Solution,
    /// Every Ritz value at the chosen threshold, ascending.
    pub energies: Vec<f64>,
    /// The measured Hamiltonian matrix.
    pub hamiltonian: Matrix<Complex>,
    /// The measured overlap matrix.
    pub overlap: Matrix<Complex>,
    /// The thresholded solve: overlap spectrum, what was dropped, condition
    /// numbers and the energy at every truncation rank.
    pub solved: Solved,
    /// Whether the Hamiltonian matrix was filled from `D` elements by the
    /// Toeplitz structure (`true`) or measured pair by pair (`false`).
    pub toeplitz_hamiltonian: bool,
    /// First-order bound on the standard deviation of the lowest Ritz value
    /// from shot noise; `None` in analytic mode.
    pub sampling_error: Option<f64>,
}

/// The matrices and the standard deviations of their elements.
struct Measured {
    h: Matrix<Complex>,
    s: Matrix<Complex>,
    sigma_h: Matrix<f64>,
    sigma_s: Matrix<f64>,
    toeplitz: bool,
}

fn spread(error: [f64; 2]) -> f64 {
    error[0].hypot(error[1])
}

/// Shots for a string of coefficient `c` out of `shots` shared among strings
/// of total weight `radius`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the product is positive and at most the shot count"
)]
fn share(readout: Readout, c: f64, radius: f64) -> Readout {
    match readout {
        Readout::Analytic => Readout::Analytic,
        Readout::Sampled { shots } => Readout::Sampled {
            shots: ((shots as f64 * c.abs() / radius).ceil() as usize).max(1),
        },
    }
}

/// `Σ_l c_l ⟨U^back ψ|P_l|U^power ψ⟩` over the non-identity strings, with
/// the standard deviation of the sum.
fn hamiltonian_element(
    ctx: &Ctx,
    meter: &mut Meter<'_, '_>,
    terms: &[(PauliString, f64)],
    radius: f64,
    power: u64,
    back: u64,
    readout: Readout,
) -> Result<(Complex, f64)> {
    let mut value = Complex::ZERO;
    let mut variance = 0.0;
    for &(string, c) in terms {
        if string == PauliString::IDENTITY {
            continue;
        }
        let word = Word {
            power,
            pauli: Some(string),
            back,
        };
        let sample = meter.read(ctx, &word, share(readout, c, radius))?;
        value += sample.value.scale(c);
        variance += c * c * spread(sample.standard_error).powi(2);
    }
    Ok((value, variance.sqrt()))
}

fn real_time(
    ctx: &Ctx,
    system: &System,
    meter: &mut Meter<'_, '_>,
    options: &Options,
) -> Result<Measured> {
    let d = options.dimension;
    let terms = real_terms(system.hamiltonian())?;
    let (center, radius) = (system.center(), system.radius());
    let analytic = meter.engine().series(ctx, d as u64 - 1)?;
    let mut z = vec![(Complex::ONE, 0.0); d];
    for m in 1..d {
        let sample = meter.read_at(ctx, &Word::power(m as u64), analytic[m], options.readout)?;
        z[m] = (sample.value, spread(sample.standard_error));
    }
    let mut s = Matrix::zeros(d, d);
    let mut sigma_s = Matrix::zeros(d, d);
    let mut h = Matrix::zeros(d, d);
    let mut sigma_h = Matrix::zeros(d, d);
    let toeplitz = meter.engine().commutes_with_hamiltonian();
    let mut by_difference = Vec::with_capacity(d);
    if toeplitz {
        for m in 0..d {
            ctx.check_cancelled()?;
            by_difference.push(hamiltonian_element(
                ctx,
                meter,
                &terms,
                radius,
                m as u64,
                0,
                options.readout,
            )?);
        }
    }
    for j in 0..d {
        for k in j..d {
            ctx.check_cancelled()?;
            let (overlap, overlap_sigma) = z[k - j];
            let (rest, rest_sigma) = if toeplitz {
                by_difference[k - j]
            } else {
                hamiltonian_element(
                    ctx,
                    meter,
                    &terms,
                    radius,
                    k as u64,
                    j as u64,
                    options.readout,
                )?
            };
            // The identity string contributes center · S_jk, from the same
            // sample as the overlap element: the deviations add linearly.
            let element = rest + overlap.scale(center);
            let sigma = center.abs().mul_add(overlap_sigma, rest_sigma);
            if j == k {
                s.set(j, j, Complex::ONE);
                h.set(j, j, Complex::real(element.re));
            } else {
                s.set(j, k, overlap);
                s.set(k, j, overlap.conj());
                h.set(j, k, element);
                h.set(k, j, element.conj());
            }
            sigma_s.set(j, k, overlap_sigma);
            sigma_s.set(k, j, overlap_sigma);
            sigma_h.set(j, k, sigma);
            sigma_h.set(k, j, sigma);
        }
    }
    Ok(Measured {
        h,
        s,
        sigma_h,
        sigma_s,
        toeplitz,
    })
}

fn chebyshev(
    ctx: &Ctx,
    meter: &mut Meter<'_, '_>,
    lambda: f64,
    options: &Options,
) -> Result<Measured> {
    let d = options.dimension;
    let top = 2 * d - 1;
    let analytic = meter.engine().series(ctx, top as u64)?;
    let mut moments = vec![(1.0, 0.0); top + 1];
    for k in 1..=top {
        ctx.check_cancelled()?;
        moments[k] =
            meter.read_real_at(ctx, &Word::power(k as u64), analytic[k].re, options.readout)?;
    }
    let mut s = Matrix::zeros(d, d);
    let mut sigma_s = Matrix::zeros(d, d);
    let mut h = Matrix::zeros(d, d);
    let mut sigma_h = Matrix::zeros(d, d);
    for j in 0..d {
        for k in 0..d {
            let diff = j.abs_diff(k);
            let pair = [j + k, diff];
            let quad = [j + k + 1, (j + k).abs_diff(1), diff + 1, diff.abs_diff(1)];
            let sum = |indices: &[usize], slot: usize| {
                indices.iter().fold(0.0, |acc, &i| {
                    acc + if slot == 0 {
                        moments[i].0
                    } else {
                        moments[i].1
                    }
                })
            };
            s.set(j, k, Complex::real(0.5 * sum(&pair, 0)));
            sigma_s.set(j, k, 0.5 * sum(&pair, 1));
            h.set(j, k, Complex::real(0.25 * lambda * sum(&quad, 0)));
            sigma_h.set(j, k, 0.25 * lambda * sum(&quad, 1));
        }
    }
    Ok(Measured {
        h,
        s,
        sigma_h,
        sigma_s,
        toeplitz: true,
    })
}

/// Build the Krylov matrices of `system` by Hadamard tests and solve the
/// thresholded generalised eigenproblem.
///
/// # Errors
/// [`QError::InvalidInput`] for a dimension of zero or a threshold outside
/// `[0, 1)`; [`QError::Unsupported`] above [`MAX_DIMENSION`]; the refusals
/// of [`Engine::new`], [`Engine::amplitude`] and [`subspace::solve`] — among
/// them [`QError::Numeric`] when the threshold leaves no direction.
pub fn run(ctx: &Ctx, system: &System, options: &Options) -> Result<Output> {
    let d = options.dimension;
    if d == 0 {
        return Err(QError::InvalidInput {
            field: "krylov.dimension".into(),
            message: "a Krylov subspace has at least one vector".into(),
        });
    }
    if d > MAX_DIMENSION {
        return Err(QError::Unsupported {
            what: format!("a Krylov subspace of dimension {d}"),
            hint: Some(format!("Krylov subspaces stop at {MAX_DIMENSION} vectors")),
        });
    }
    let engine = Engine::new(ctx, system, options.unitary)?;
    let mut meter = Meter::new(ctx, &engine, options.seed);
    let measured = match engine.normalisation() {
        Some(lambda) => chebyshev(ctx, &mut meter, lambda, options)?,
        None => real_time(ctx, system, &mut meter, options)?,
    };
    let solved = subspace::solve(ctx, &measured.h, &measured.s, options.threshold)?;
    let sampling_error = match options.readout {
        Readout::Analytic => None,
        Readout::Sampled { .. } => {
            Some(solved.first_order_error(0, &measured.sigma_h, &measured.sigma_s)?)
        }
    };
    let solution = Solution {
        method: if engine.normalisation().is_some() {
            "Chebyshev Krylov diagonalisation"
        } else {
            "real-time Krylov diagonalisation"
        },
        energy: solved.energies[0],
        error: sampling_error,
        failure_probability: None,
        assurance: if sampling_error.is_some() {
            Assurance::Estimate
        } else {
            Assurance::Heuristic
        },
        cost: meter.cost(),
        overlap: Overlap::Nonzero,
        trotter: engine.trotter_term(ctx)?,
        classical: system.classical()?,
    };
    Ok(Output {
        solution,
        energies: solved.energies.clone(),
        hamiltonian: measured.h,
        overlap: measured.s,
        solved,
        toeplitz_hamiltonian: measured.toeplitz,
        sampling_error,
    })
}
