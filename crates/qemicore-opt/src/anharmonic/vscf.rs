//! Vibrational self-consistent field on the Watson Hamiltonian.
//!
//! # The method
//!
//! The wavefunction is one product of single-mode functions ("modals"),
//! `Ψ = Π_m φ_m(q_m)`. Each modal is an eigenfunction of that mode's
//! Hamiltonian averaged over all the others,
//!
//! ```text
//! h_m = (ω_m/2)(p_m² + q_m²) + Σ_{t ∋ m} c_t q_m^{n_tm} Π_{l ≠ m} ⟨φ_l|q_l^{n_tl}|φ_l⟩
//! ```
//!
//! and the averages depend on the modals, so the equations are iterated. Each
//! modal is expanded in the harmonic-oscillator functions of its own mode —
//! [`Hamiltonian::levels`] of them, with the matrix elements of `qⁿ` exact
//! ([`super::ho`]) — so `h_m` is a small dense matrix and one iteration is one
//! symmetric diagonalization per mode.
//!
//! The calculation is **state-specific**: [`run`] is given the quanta in each
//! mode and occupies the modal with that index in each `h_m`. The ground state
//! is all zeros; a fundamental is a one in one place. Different states have
//! different effective potentials and therefore different, mutually
//! non-orthogonal product functions. The modals of *one* state are orthonormal
//! and are what [`super::vci`] can use as its basis.
//!
//! Modes are updated in order within a sweep, each seeing the averages already
//! updated in that sweep. That is a fixed order, so the result is
//! deterministic; there is no parallelism here.
//!
//! # Convergence is the residual, not the energy change
//!
//! After every sweep each `h_m` is rebuilt from the final averages and the
//! occupied modal tested against it: `‖h_m φ_m − ε_m φ_m‖`. An energy that has
//! stopped changing can belong to an oscillation between two sets of modals;
//! a vanishing residual cannot. Failure to reach
//! [`Settings::residual_tolerance`] is an error, never a returned number.
//!
//! # What it is exact for
//!
//! A separable potential. With no term coupling two modes the averages drop
//! out, every `h_m` is the exact one-dimensional Hamiltonian in its basis, and
//! the VSCF energy is the sum of independent diagonalizations — which is the
//! first thing the tests check. For a coupled potential VSCF is a variational
//! upper bound on the ground state of the truncated operator, and the
//! correlation it misses is what [`super::vci`] recovers.
//!
//! The Hamiltonian is the pure-vibrational one of [`super::watson`]: the
//! vibrational angular momentum coupling and the Watson pseudopotential are
//! not included, and the result carries that as [`Vscf::omitted`].

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use super::watson::{Hamiltonian, MAX_DEGREE};
use super::{OmittedTerm, eigh_scaled, invalid, numeric};

/// Default residual threshold, in cm⁻¹.
///
/// Six orders below a wavenumber. Tighter than any quantity derived from the
/// modals needs — the energy error is second order in it — and clear of the
/// floor a symmetric eigensolver leaves on a matrix whose entries reach
/// `10⁵` cm⁻¹, which is about `10⁻⁹`.
pub const DEFAULT_RESIDUAL_TOLERANCE: f64 = 1e-6;

/// Default sweep ceiling.
pub const DEFAULT_MAX_ITERATIONS: usize = 200;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Sweep ceiling; exceeding it is an error.
    pub max_iterations: usize,
    /// Largest `‖h_m φ_m − ε_m φ_m‖` over modes that counts as converged, in
    /// cm⁻¹.
    pub residual_tolerance: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_iterations: DEFAULT_MAX_ITERATIONS,
            residual_tolerance: DEFAULT_RESIDUAL_TOLERANCE,
        }
    }
}

/// A converged VSCF state.
#[derive(Debug, Clone)]
pub struct Vscf {
    /// Total vibrational energy `⟨Ψ|H|Ψ⟩`, in cm⁻¹, including the zero-point
    /// energy.
    pub energy: f64,
    /// The quanta per mode this state was converged for.
    pub occupation: Vec<usize>,
    /// For each mode, the eigenvalues of its final effective Hamiltonian, in
    /// cm⁻¹, ascending. They are modal energies in the field of the occupied
    /// state, not excitation energies.
    pub modal_energies: Vec<Vec<f64>>,
    /// For each mode, all modals of the final effective Hamiltonian as
    /// columns over that mode's harmonic-oscillator basis. Column `n` is the
    /// `n`-th modal; the occupied one is column `occupation[mode]`.
    pub modals: Vec<Matrix<f64>>,
    /// Sweeps taken.
    pub iterations: usize,
    /// Final residual, in cm⁻¹.
    pub residual: f64,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

/// Converge the product state with `occupation[m]` quanta in mode `m`.
///
/// # Errors
/// - [`QError::InvalidInput`] if `occupation` has the wrong length or asks
///   for a level the mode's basis does not have, or for non-positive
///   thresholds.
/// - [`QError::ScfNoConvergence`] if the residual is still above tolerance
///   after [`Settings::max_iterations`] sweeps.
/// - [`QError::Numeric`] for a non-finite energy, and the eigensolver's
///   failures; [`QError::Cancelled`] from the context.
pub fn run(
    ctx: &Ctx,
    hamiltonian: &Hamiltonian,
    occupation: &[usize],
    settings: &Settings,
) -> Result<Vscf> {
    ctx.check_cancelled()?;
    let modes = hamiltonian.modes();
    if occupation.len() != modes
        || occupation
            .iter()
            .zip(hamiltonian.levels())
            .any(|(quanta, levels)| quanta >= levels)
    {
        return Err(invalid(
            "vscf.occupation",
            format!(
                "expected one quantum number per mode, each below that mode's retained \
                 levels {:?}; got {occupation:?}",
                hamiltonian.levels()
            ),
        ));
    }
    if settings.max_iterations == 0
        || !settings.residual_tolerance.is_finite()
        || settings.residual_tolerance <= 0.0
    {
        return Err(invalid(
            "vscf.settings",
            "expected a positive sweep ceiling and a positive finite residual tolerance",
        ));
    }
    let stage = ctx.stage("vscf");
    let ctx = &*stage;

    let operators = Operators::new(hamiltonian);
    // Start from the harmonic-oscillator product state.
    let mut state: Vec<Modal> = (0..modes)
        .map(|mode| {
            let levels = hamiltonian.levels()[mode];
            let mut vectors = Matrix::zeros(levels, levels);
            for n in 0..levels {
                vectors.set(n, n, 1.0);
            }
            Modal::new(&operators, mode, Vec::new(), vectors, occupation[mode])
        })
        .collect();

    let mut residual = f64::INFINITY;
    for iteration in 1..=settings.max_iterations {
        ctx.check_cancelled()?;
        for mode in 0..modes {
            let effective = operators.effective(hamiltonian, mode, &state);
            let (values, vectors) = eigh_scaled(ctx, &effective)?;
            state[mode] = Modal::new(&operators, mode, values, vectors, occupation[mode]);
        }
        residual = 0.0;
        for mode in 0..modes {
            let effective = operators.effective(hamiltonian, mode, &state);
            residual = residual.max(state[mode].residual(&effective));
        }
        ctx.progress(
            Some(u64::try_from(iteration).unwrap_or(u64::MAX)),
            Some(residual),
            None,
        );
        if !residual.is_finite() {
            return Err(numeric("vscf", "non-finite modal residual"));
        }
        if residual <= settings.residual_tolerance {
            let energy = operators.energy(hamiltonian, &state);
            if !energy.is_finite() {
                return Err(numeric("vscf", "non-finite energy"));
            }
            return Ok(Vscf {
                energy,
                occupation: occupation.to_vec(),
                modal_energies: state.iter().map(|modal| modal.energies.clone()).collect(),
                modals: state.into_iter().map(|modal| modal.vectors).collect(),
                iterations: iteration,
                residual,
                omitted: hamiltonian.omitted().to_vec(),
            });
        }
    }
    Err(QError::ScfNoConvergence {
        iterations: u32::try_from(settings.max_iterations).unwrap_or(u32::MAX),
        residual,
        threshold: settings.residual_tolerance,
        stage: "vscf".into(),
    })
}

/// The one-mode matrices every sweep reuses.
struct Operators {
    /// `[mode]`: `(ω/2)(p² + q²)`.
    harmonic: Vec<Matrix<f64>>,
    /// `[mode][power]`: `P q^power P`, `power = 0..=MAX_DEGREE`.
    powers: Vec<Vec<Matrix<f64>>>,
}

impl Operators {
    fn new(hamiltonian: &Hamiltonian) -> Self {
        let modes = hamiltonian.modes();
        Self {
            harmonic: (0..modes).map(|m| hamiltonian.harmonic_matrix(m)).collect(),
            powers: (0..modes)
                .map(|m| {
                    (0..=MAX_DEGREE)
                        .map(|power| hamiltonian.position_power(m, power))
                        .collect()
                })
                .collect(),
        }
    }

    /// `h_mode` in the field of every other mode's occupied modal.
    fn effective(&self, hamiltonian: &Hamiltonian, mode: usize, state: &[Modal]) -> Matrix<f64> {
        let levels = hamiltonian.levels()[mode];
        let mut out = self.harmonic[mode].clone();
        for term in hamiltonian.terms() {
            let Some((_, own)) = term.powers.iter().find(|(m, _)| *m == mode) else {
                continue;
            };
            let mut weight = term.coefficient;
            for (other, power) in &term.powers {
                if *other != mode {
                    weight *= state[*other].means[*power];
                }
            }
            let operator = &self.powers[mode][*own];
            for j in 0..levels {
                for i in 0..levels {
                    out.set(i, j, out.get(i, j) + weight * operator.get(i, j));
                }
            }
        }
        out
    }

    /// `⟨Ψ|H|Ψ⟩` for the product of occupied modals.
    fn energy(&self, hamiltonian: &Hamiltonian, state: &[Modal]) -> f64 {
        let mut energy = 0.0;
        for (mode, modal) in state.iter().enumerate() {
            energy += modal.expectation(&self.harmonic[mode]);
        }
        for term in hamiltonian.terms() {
            let mut product = term.coefficient;
            for (mode, power) in &term.powers {
                product *= state[*mode].means[*power];
            }
            energy += product;
        }
        energy
    }
}

/// One mode's modals and the occupied one's moments.
struct Modal {
    energies: Vec<f64>,
    vectors: Matrix<f64>,
    occupied: usize,
    /// `⟨φ|q^power|φ⟩` for the occupied modal, `power = 0..=MAX_DEGREE`.
    means: Vec<f64>,
}

impl Modal {
    fn new(
        operators: &Operators,
        mode: usize,
        energies: Vec<f64>,
        vectors: Matrix<f64>,
        occupied: usize,
    ) -> Self {
        let mut modal = Self {
            energies,
            vectors,
            occupied,
            means: Vec::new(),
        };
        modal.means = operators.powers[mode]
            .iter()
            .map(|operator| modal.expectation(operator))
            .collect();
        modal
    }

    fn expectation(&self, operator: &Matrix<f64>) -> f64 {
        let c = self.vectors.column(self.occupied);
        let mut sum = 0.0;
        for (j, cj) in c.iter().enumerate() {
            for (i, ci) in c.iter().enumerate() {
                sum += ci * operator.get(i, j) * cj;
            }
        }
        sum
    }

    /// `‖h φ − ⟨h⟩ φ‖` for the occupied modal.
    fn residual(&self, effective: &Matrix<f64>) -> f64 {
        let c = self.vectors.column(self.occupied);
        let mean = self.expectation(effective);
        let mut norm2 = 0.0;
        for (i, ci) in c.iter().enumerate() {
            let mut applied = 0.0;
            for (j, cj) in c.iter().enumerate() {
                applied += effective.get(i, j) * cj;
            }
            norm2 += (applied - mean * ci).powi(2);
        }
        norm2.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anharmonic::watson::Monomial;

    #[test]
    fn a_harmonic_operator_converges_in_one_sweep_to_the_ladder() {
        let h = Hamiltonian::new(&[500.0, 1700.0], vec![], &[6, 6], &[]).unwrap();
        let ground = run(&Ctx::new(), &h, &[0, 0], &Settings::default()).unwrap();
        assert_eq!(ground.iterations, 1);
        assert!((ground.energy - 1100.0).abs() < 1e-9);
        let excited = run(&Ctx::new(), &h, &[2, 1], &Settings::default()).unwrap();
        assert!((excited.energy - (1100.0 + 1000.0 + 1700.0)).abs() < 1e-9);
        assert!((excited.modal_energies[1][3] - 1700.0 * 3.5).abs() < 1e-9);
    }

    #[test]
    fn bad_requests_and_non_convergence_are_errors() {
        let coupled = Monomial {
            powers: vec![(0, 2), (1, 1)],
            coefficient: 40.0,
        };
        let h = Hamiltonian::new(&[500.0, 1700.0], vec![coupled], &[6, 6], &[]).unwrap();
        let ctx = Ctx::new();
        assert!(run(&ctx, &h, &[0], &Settings::default()).is_err());
        assert!(run(&ctx, &h, &[6, 0], &Settings::default()).is_err());
        let zero = Settings {
            max_iterations: 0,
            ..Settings::default()
        };
        assert!(run(&ctx, &h, &[0, 0], &zero).is_err());
        let starved = Settings {
            max_iterations: 1,
            residual_tolerance: 1e-300,
        };
        assert!(matches!(
            run(&ctx, &h, &[0, 0], &starved),
            Err(QError::ScfNoConvergence { iterations: 1, .. })
        ));
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &h, &[0, 0], &Settings::default()),
            Err(QError::Cancelled { .. })
        ));
    }
}
