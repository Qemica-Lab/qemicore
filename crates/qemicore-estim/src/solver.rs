//! What the early-fault-tolerant solvers share: the problem they are given,
//! the cost they account, and the result they return.
//!
//! # Depth against repetitions
//!
//! The algorithms of this regime ([`crate::statistical_phase_estimation`],
//! [`crate::gaussian_filter`], [`crate::robust_phase_estimation`],
//! [`crate::krylov`], [`crate::subspace_expansion`]) differ from textbook
//! phase estimation in one trade: shorter circuits, run more often. A result
//! that reports one side of it says nothing, so every solver returns a
//! [`Cost`] with both — the deepest single circuit (controlled applications
//! of the base unitary, and the evolution time that is) and the repetitions
//! (distinct circuits, shots, and the evolution time summed over shots).
//!
//! # The solver shape
//!
//! A quantum solver stands behind a classical default. [`Solution`] therefore
//! carries, beside the energy and what it rests on ([`Assurance`]), the
//! overlap assumption the guarantee needs ([`Overlap`]), the product-formula
//! error as its own labelled term ([`TrotterTerm`]) and — when the system is
//! small enough to diagonalise — the exact answer
//! ([`crate::exact::Classical`]). There is no trait: the solvers have
//! different inputs, and a plain struct is what a caller compares.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::ConfidenceBasis;
use qemicore_common::{QError, Result};
use qemicore_ops::{PauliString, PauliSum};
use qemicore_qir::pauli_rotation::real_terms;
use qemicore_sim::statevector::Statevector;

use crate::exact::{Classical, Spectrum};
use crate::stats::Confidence;

/// What a reported energy rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assurance {
    /// A finite-sample inequality or an exact identity with every constant
    /// derived in the module that states it; holds under the stated overlap
    /// assumption.
    Bound,
    /// A first-order or central-limit error estimate from measured variances.
    Estimate,
    /// No error statement: the number is the output of a procedure whose
    /// accuracy on this input is not established.
    Heuristic,
}

impl Assurance {
    /// The basis this maps to in the error-budget schema. An estimate maps
    /// to `Heuristic` for the reason [`Confidence::schema_basis`] gives.
    #[must_use]
    pub const fn schema_basis(self) -> ConfidenceBasis {
        match self {
            Self::Bound => ConfidenceBasis::Bound,
            Self::Estimate | Self::Heuristic => ConfidenceBasis::Heuristic,
        }
    }
}

impl From<Confidence> for Assurance {
    fn from(confidence: Confidence) -> Self {
        match confidence {
            Confidence::Bound => Self::Bound,
            Confidence::Estimate => Self::Estimate,
        }
    }
}

/// How many repetitions a solver with a finite-sample guarantee spends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sampling {
    /// Exact expectation values: the limit of infinitely many repetitions.
    Analytic,
    /// The count the solver's own bound asks for at the stated failure
    /// probability.
    Guaranteed,
    /// A fixed count; the guarantee holds only when it is at least the
    /// bound's, and the result is labelled accordingly.
    Fixed(usize),
}

/// The assumption about the initial state a solver's statement needs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Overlap {
    /// The weight `p₀` on the target level is at least this. Supplied by the
    /// caller; the solver cannot check it without the spectrum.
    AtLeast(f64),
    /// The weight on the target level is not zero; nothing quantitative.
    Nonzero,
}

/// The product-formula error of a base unitary, measured on its circuit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrotterTerm {
    /// `‖S − e^{-iHτ}‖_F` for the lowered step `S`: an upper bound on the
    /// spectral-norm distance, and so on the error of any `⟨ψ|S|ψ⟩`.
    pub unitary_distance: f64,
    /// `(2/τ)·arcsin(distance/2)`: both unitaries are normal, so every
    /// eigenvalue of one lies within the distance of an eigenvalue of the
    /// other (Bauer–Fike with condition number one), and this is the chord
    /// turned into an energy. Infinite when the distance is two or more.
    pub energy_bound: f64,
}

impl TrotterTerm {
    /// The term for a unitary at `distance` from `e^{-iH·time}`.
    #[must_use]
    pub fn new(distance: f64, time: f64) -> Self {
        let energy_bound = if distance < 2.0 && time != 0.0 {
            2.0 * (distance / 2.0).asin() / time.abs()
        } else {
            f64::INFINITY
        };
        Self {
            unitary_distance: distance,
            energy_bound,
        }
    }
}

/// Circuit depth and repetitions, accounted together.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cost {
    /// Controlled applications of the base unitary in the deepest circuit.
    pub max_depth: u64,
    /// Evolution time of the deepest circuit, in the Hamiltonian's inverse
    /// units; zero for a walk operator, whose depth is its count.
    pub max_evolution_time: f64,
    /// Distinct circuits.
    pub circuits: u64,
    /// Shots over all circuits: the number of state preparations. Zero in
    /// analytic mode, where expectation values are read off the state.
    pub repetitions: u64,
    /// Controlled applications summed over shots.
    pub total_depth: f64,
    /// Evolution time summed over shots.
    pub total_evolution_time: f64,
}

impl Cost {
    /// Account one circuit of `depth` controlled applications and evolution
    /// time `time`, run `shots` times.
    pub fn record(&mut self, depth: u64, time: f64, shots: u64) {
        self.max_depth = self.max_depth.max(depth);
        self.max_evolution_time = self.max_evolution_time.max(time);
        self.circuits += 1;
        self.repetitions += shots;
        self.total_depth += depth as f64 * shots as f64;
        self.total_evolution_time += time * shots as f64;
    }

    /// Both accounts together.
    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        Self {
            max_depth: self.max_depth.max(other.max_depth),
            max_evolution_time: self.max_evolution_time.max(other.max_evolution_time),
            circuits: self.circuits + other.circuits,
            repetitions: self.repetitions + other.repetitions,
            total_depth: self.total_depth + other.total_depth,
            total_evolution_time: self.total_evolution_time + other.total_evolution_time,
        }
    }
}

/// The common result of a solver.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Which algorithm produced it.
    pub method: &'static str,
    /// The energy estimate, in the Hamiltonian's units.
    pub energy: f64,
    /// The error the method states for the energy, product-formula error
    /// excluded; `None` when it states none. For the methods with a
    /// finite-sample guarantee it is a half-width that holds with
    /// probability `1 − failure_probability`. For the subspace methods with
    /// sampled matrices it is a first-order bound on one standard deviation
    /// of the shot noise, and says nothing about how far the subspace's
    /// best energy lies from the true one.
    pub error: Option<f64>,
    /// The probability with which the half-width may fail, where the method
    /// states one.
    pub failure_probability: Option<f64>,
    /// What the half-width rests on.
    pub assurance: Assurance,
    /// Depth and repetitions.
    pub cost: Cost,
    /// The overlap assumption the statement needs.
    pub overlap: Overlap,
    /// The product-formula error, when the unitary is one and the system is
    /// small enough to measure it; `None` otherwise — including for a
    /// product formula too large to compare, whose energy is then that of
    /// the formula's effective Hamiltonian and is not corrected.
    pub trotter: Option<TrotterTerm>,
    /// Exact diagonalisation, when the system carries its spectrum.
    pub classical: Option<Classical>,
}

/// A Hamiltonian and the state the algorithms start from.
#[derive(Debug, Clone)]
pub struct System {
    hamiltonian: PauliSum,
    state: Statevector,
    center: f64,
    radius: f64,
    spectrum: Option<Spectrum>,
}

impl System {
    /// The problem `hamiltonian` on `state`, without its spectrum: only
    /// circuit unitaries can be used, and results carry no classical default.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a Hamiltonian that is not Hermitian, not
    /// finite or acts outside its register, or a state on another register;
    /// [`QError::Unsupported`] above [`crate::measure::MAX_QUBITS`] qubits.
    pub fn new(hamiltonian: &PauliSum, state: &Statevector) -> Result<Self> {
        let terms = real_terms(hamiltonian)?;
        crate::measure::check_register(state, hamiltonian.qubits())?;
        let (mut center, mut radius) = (0.0, 0.0);
        for (string, coefficient) in terms {
            if string == PauliString::IDENTITY {
                center = coefficient;
            } else {
                radius += coefficient.abs();
            }
        }
        Ok(Self {
            hamiltonian: hamiltonian.clone(),
            state: state.clone(),
            center,
            radius,
            spectrum: None,
        })
    }

    /// As [`Self::new`], with the exact spectrum: the exact-evolution oracle
    /// becomes available and every result carries the classical default.
    ///
    /// # Errors
    /// As [`Self::new`] and [`Spectrum::new`].
    pub fn with_spectrum(ctx: &Ctx, hamiltonian: &PauliSum, state: &Statevector) -> Result<Self> {
        let mut system = Self::new(hamiltonian, state)?;
        system.spectrum = Some(Spectrum::new(ctx, hamiltonian)?);
        Ok(system)
    }

    /// As [`Self::new`], with the spectrum of the particle-number sector the
    /// state lies in ([`Spectrum::in_sector`]) when there is one to hold: the
    /// state is in one sector, the sector is within
    /// [`crate::exact::MAX_SECTOR_DIMENSION`] states and the Hamiltonian
    /// conserves it. Otherwise the system of [`Self::new`], without a
    /// spectrum, and whatever needs one refuses as it did.
    ///
    /// For a register above [`crate::exact::MAX_EXACT_QUBITS`], where the
    /// whole spectrum is not offered: sixteen qubits of eight electrons are
    /// 65 536 amplitudes and a block of 4900.
    ///
    /// # Errors
    /// As [`Self::new`]; [`QError::MemoryExceeded`] and [`QError::Cancelled`]
    /// from the diagonalisation.
    pub fn with_sector_spectrum(
        ctx: &Ctx,
        hamiltonian: &PauliSum,
        state: &Statevector,
    ) -> Result<Self> {
        let mut system = Self::new(hamiltonian, state)?;
        let Some((even, odd)) = crate::exact::sector_of(hamiltonian.qubits(), state.amplitudes())
        else {
            return Ok(system);
        };
        match Spectrum::in_sector(ctx, hamiltonian, even, odd) {
            Ok(spectrum) => system.spectrum = Some(spectrum),
            Err(QError::Unsupported { .. }) => {}
            Err(other) => return Err(other),
        }
        Ok(system)
    }

    /// The Hamiltonian.
    #[must_use]
    pub const fn hamiltonian(&self) -> &PauliSum {
        &self.hamiltonian
    }

    /// The initial state.
    #[must_use]
    pub const fn state(&self) -> &Statevector {
        &self.state
    }

    /// Number of system qubits.
    #[must_use]
    pub fn qubits(&self) -> usize {
        self.hamiltonian.qubits()
    }

    /// The coefficient of the identity: the centre of the interval
    /// `[center − radius, center + radius]` that holds the spectrum.
    #[must_use]
    pub const fn center(&self) -> f64 {
        self.center
    }

    /// `Σ|c_l|` over the non-identity strings: a bound on `‖H − center‖`,
    /// since every Pauli string has norm one.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// The spectrum, when the system was built with one.
    #[must_use]
    pub const fn spectrum(&self) -> Option<&Spectrum> {
        self.spectrum.as_ref()
    }

    /// The spectrum, or the refusal that names what needs it.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the system has no spectrum.
    pub fn require_spectrum(&self, what: &str) -> Result<&Spectrum> {
        self.spectrum.as_ref().ok_or_else(|| QError::Unsupported {
            what: format!("{what} without the exact spectrum"),
            hint: Some(format!(
                "build the system with System::with_spectrum (at most {} qubits) or, for a \
                 state of one particle-number sector of at most {} states that the \
                 Hamiltonian conserves, System::with_sector_spectrum; or use a \
                 product-formula or walk unitary",
                crate::exact::MAX_EXACT_QUBITS,
                crate::exact::MAX_SECTOR_DIMENSION
            )),
        })
    }

    /// The classical default, when the system carries its spectrum.
    ///
    /// # Errors
    /// As [`Spectrum::classical`].
    pub fn classical(&self) -> Result<Option<Classical>> {
        self.spectrum
            .as_ref()
            .map(|spectrum| spectrum.classical(self.state.amplitudes()))
            .transpose()
    }

    /// `⟨ψ|H|ψ⟩`.
    ///
    /// # Errors
    /// [`QError::Cancelled`].
    pub fn mean_energy(&self, ctx: &Ctx) -> Result<f64> {
        Ok(self.state.expectation_sum(ctx, &self.hamiltonian)?.re)
    }
}

/// A positive finite number.
///
/// # Errors
/// [`QError::InvalidInput`] naming `field`.
pub(crate) fn positive(field: &str, value: f64) -> Result<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(QError::InvalidInput {
            field: field.into(),
            message: format!("{value} is not a positive finite number"),
        })
    }
}

/// A probability strictly between zero and one.
///
/// # Errors
/// [`QError::InvalidInput`] naming `field`.
pub(crate) fn probability(field: &str, value: f64) -> Result<f64> {
    if value > 0.0 && value < 1.0 {
        Ok(value)
    } else {
        Err(QError::InvalidInput {
            field: field.into(),
            message: format!("{value} is not a probability strictly between 0 and 1"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_accounts_depth_and_repetitions_together() {
        let mut cost = Cost::default();
        cost.record(3, 1.5, 10);
        cost.record(8, 4.0, 2);
        assert_eq!(cost.max_depth, 8);
        assert_eq!(cost.circuits, 2);
        assert_eq!(cost.repetitions, 12);
        assert!((cost.total_evolution_time - 23.0).abs() < 1e-12);
        assert!((cost.total_depth - 46.0).abs() < 1e-12);
        let twice = cost.plus(cost);
        assert_eq!(twice.repetitions, 24);
        assert_eq!(twice.max_depth, 8);
    }

    #[test]
    fn a_trotter_term_turns_a_chord_into_an_energy() {
        let term = TrotterTerm::new(1.0, 0.5);
        // A chord of one subtends π/3.
        assert!((term.energy_bound - 2.0 * std::f64::consts::FRAC_PI_3).abs() < 1e-12);
        assert!(TrotterTerm::new(2.5, 1.0).energy_bound.is_infinite());
        assert_eq!(Assurance::from(Confidence::Bound), Assurance::Bound);
    }
}
