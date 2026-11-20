//! Every numerical control of the Gaussian Bloch route, in one place.
//!
//! Nothing here is a physical approximation except the auxiliary basis, which
//! is an input of the [`crate::Cell`] and not a number, and the smearing
//! width of [`Settings::occupations`], which changes the state computed and
//! is reported with it. Each field below is a
//! truncation of a sum that converges absolutely, so the energy must not
//! depend on any of them beyond the estimate the run reports, and the test
//! suite varies each one to check exactly that.

use qemicore_common::{QError, Result};

use crate::occupations::Occupations;

/// How the exchange matrix of a self-consistent cycle is contracted from
/// the fitted tensors.
///
/// Both forms are the same matrix: with `P(k') = W(k') W†(k')`,
/// `B P B† = (B W)(B W)†`. They differ in the order of the floating-point
/// sums, so a state converged with one differs from the other at rounding
/// level, which is why the form that has always been used stays the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExchangeContraction {
    /// `B(k,k') P(k') B†(k,k')` with the full density matrix: two `N × N`
    /// products per auxiliary function and k-pair.
    #[default]
    Density,
    /// `(B W)(B W)†` with `W` the occupied orbitals scaled by the square
    /// roots of their occupations: `N² N_occ` work per auxiliary function and
    /// k-pair in place of `2 N³`. A Fock build whose density was not made
    /// from orbitals with occupations of one sign (the start with site
    /// moments of the unrestricted cycle, a negative Methfessel–Paxton
    /// occupation, and the energy functional evaluated at given densities)
    /// uses [`ExchangeContraction::Density`] for that build.
    Orbitals,
}

/// Which of the fitted k-pair tensors a fit keeps in memory.
///
/// The auxiliary and the orbital functions are real, so the tensors of the
/// four pairs `(k_i, k_j)`, `(k_j, k_i)`, `(−k_i, −k_j)` and `(−k_j, −k_i)`
/// are one tensor up to a transposition of the orbital indices and a complex
/// conjugation. [`PairStorage::Unique`] sums, fits and keeps one of them and
/// rebuilds the others when they are read
/// ([`crate::fitting::Fitted::tensor`]).
///
/// The rebuilt tensor is not the bits of the one [`PairStorage::Every`]
/// stores: the partner there is summed on its own, with its own Bloch
/// phases and its own factorisation of the metric, and agrees with the
/// rebuilt one to rounding only. A state converged on one storage therefore
/// differs from the other at rounding level, which is why the storage that
/// has always been used stays the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PairStorage {
    /// One tensor for every pair asked for: `N_k²` for every ordered pair.
    #[default]
    Every,
    /// One tensor for each set of pairs related by transposition and time
    /// reversal: about `N_k²/4` on a large mesh, `N_k (N_k + 1)/2` on a mesh
    /// whose points are all their own inverses.
    Unique,
}

/// How the Coulomb interaction of the fit is divided between a real-space
/// and a reciprocal lattice sum.
///
/// Both schemes evaluate the same two lattice sums, the metric and the
/// three-centre integrals without their zero-wavevector component, and differ
/// only in what they truncate; see [`crate::fitting`]. A state converged on
/// one differs from the other by the truncation errors of both, which is
/// fit-error level and not rounding, so the scheme that has always been used
/// stays the default.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FitScheme {
    /// Compensating Gaussians of the one exponent [`Settings::eta`] on every
    /// auxiliary function (Sun, Berkelbach, McClain and Chan, 2017).
    #[default]
    Compensated,
    /// The Coulomb kernel divided as `erfc(ωr)/r + erf(ωr)/r` (Ye and
    /// Berkelbach, 2021): the first part of the compact primitives summed in
    /// real space, the second part and everything diffuse in reciprocal
    /// space. [`Settings::eta`] is not read.
    RangeSeparated {
        /// The range-separation parameter `ω`, in Bohr⁻¹. Larger values
        /// shorten the real-space sums and lengthen the reciprocal one.
        omega: f64,
    },
}

impl FitScheme {
    /// The range-separation parameter of [`FitScheme::range_separated`], in
    /// Bohr⁻¹, chosen from the measurements recorded in the method card of
    /// [`crate::fitting`].
    pub const DEFAULT_OMEGA: f64 = 0.6;

    /// The range-separated scheme at [`FitScheme::DEFAULT_OMEGA`].
    #[must_use]
    pub fn range_separated() -> Self {
        Self::RangeSeparated {
            omega: Self::DEFAULT_OMEGA,
        }
    }

    /// The exponent, in Bohr⁻², whose Gaussian `exp(−p²/4·)` bounds every
    /// term of the reciprocal sum: `eta` for the compensated scheme, `ω²` for
    /// the range-separated one.
    #[must_use]
    pub fn exponent(self, eta: f64) -> f64 {
        match self {
            Self::Compensated => eta,
            Self::RangeSeparated { omega } => omega * omega,
        }
    }
}

/// Controls of the lattice sums, the fit and the self-consistent cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// An orbital shell pair `(μ₀, ν_T)` enters every lattice sum while its
    /// rigorous overlap or kinetic bound is at least this, in atomic units.
    pub pair_threshold: f64,
    /// A short-range three- or two-centre term enters while its estimate is at
    /// least this, in Hartree.
    pub short_range_threshold: f64,
    /// The reciprocal sum of the smooth part runs to the wavevector at which
    /// its Gaussian weight has fallen to this.
    pub reciprocal_threshold: f64,
    /// Exponent of the compensating Gaussians that separate the Coulomb
    /// interaction into a short-range and a smooth part, in Bohr⁻².
    pub eta: f64,
    /// Pivot floor of the Coulomb metric relative to its largest diagonal:
    /// auxiliary functions below it are left out of the fit and counted.
    pub metric_threshold: f64,
    /// Eigenvalues of `S(k)` below this are projected out and counted.
    pub linear_dependency_threshold: f64,
    /// An eigenvalue of `S(k)` below this refuses the calculation: the Bloch
    /// basis is linearly dependent beyond what projection can repair.
    pub condition_refusal: f64,
    /// Largest orbital-gradient element `X†(FPS − SPF)X` at convergence, in
    /// Hartree, over every k-point.
    pub convergence: f64,
    /// Fock builds allowed before the cycle is declared not converged.
    pub max_iterations: u32,
    /// Fock matrices kept for the Pulay extrapolation.
    pub diis_space: usize,
    /// Smallest gap, in Hartree, between the highest occupied and the lowest
    /// empty band over the whole mesh for which fixed occupations are accepted.
    pub minimum_gap: f64,
    /// How the bands are filled: fixed, for insulators, or smeared, for
    /// metals and small-gap states (see [`crate::occupations`]).
    pub occupations: Occupations,
    /// How the exchange matrix is contracted. Both choices give the same
    /// matrix up to rounding; see [`ExchangeContraction`].
    pub exchange_contraction: ExchangeContraction,
    /// Which fitted tensors are kept: every pair, or one per set related by
    /// transposition and time reversal. Both give the same integrals up to
    /// rounding; see [`PairStorage`].
    pub pair_storage: PairStorage,
    /// How the Coulomb interaction of the fit is divided between real and
    /// reciprocal space; see [`FitScheme`].
    pub fit: FitScheme,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            pair_threshold: 1e-9,
            short_range_threshold: 1e-9,
            reciprocal_threshold: 1e-10,
            eta: 0.2,
            metric_threshold: 1e-9,
            linear_dependency_threshold: 1e-6,
            condition_refusal: 1e-10,
            convergence: 1e-7,
            max_iterations: 60,
            diis_space: 8,
            minimum_gap: 1e-3,
            occupations: Occupations::Fixed,
            exchange_contraction: ExchangeContraction::Density,
            pair_storage: PairStorage::Every,
            fit: FitScheme::Compensated,
        }
    }
}

impl Settings {
    /// Wavevector length at which the reciprocal sum stops, in Bohr⁻¹.
    ///
    /// The smooth functions carry `exp(−p²/4η)`, so this is where that factor
    /// equals [`Settings::reciprocal_threshold`]; with
    /// [`FitScheme::RangeSeparated`] the factor is `exp(−p²/4ω²)`.
    #[must_use]
    pub fn reciprocal_cutoff(&self) -> f64 {
        2.0 * (self.fit.exponent(self.eta) * (1.0 / self.reciprocal_threshold).ln()).sqrt()
    }

    /// Check every field against its allowed range.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the first field out of range.
    pub fn validate(&self) -> Result<()> {
        let unit = |name: &str, value: f64, low: f64, high: f64| {
            if value.is_finite() && value >= low && value <= high {
                Ok(())
            } else {
                Err(QError::InvalidInput {
                    field: format!("gbloch.{name}"),
                    message: format!("{value:e} is outside {low:e}..={high:e}"),
                })
            }
        };
        unit("pair_threshold", self.pair_threshold, 1e-14, 1e-3)?;
        unit(
            "short_range_threshold",
            self.short_range_threshold,
            1e-14,
            1e-3,
        )?;
        unit(
            "reciprocal_threshold",
            self.reciprocal_threshold,
            1e-16,
            1e-3,
        )?;
        unit("eta", self.eta, 0.01, 10.0)?;
        if let FitScheme::RangeSeparated { omega } = self.fit {
            unit("fit.omega", omega, 0.1, 3.0)?;
        }
        unit("metric_threshold", self.metric_threshold, 1e-14, 1e-4)?;
        unit(
            "linear_dependency_threshold",
            self.linear_dependency_threshold,
            1e-10,
            1e-2,
        )?;
        unit(
            "condition_refusal",
            self.condition_refusal,
            1e-14,
            self.linear_dependency_threshold,
        )?;
        unit("convergence", self.convergence, 1e-12, 1e-2)?;
        unit("minimum_gap", self.minimum_gap, 0.0, 10.0)?;
        self.occupations.validate()?;
        if self.max_iterations == 0 || self.diis_space == 0 || self.diis_space > 32 {
            return Err(QError::InvalidInput {
                field: "gbloch.max_iterations".into(),
                message: "needs at least one iteration and a DIIS space of 1..=32".into(),
            });
        }
        Ok(())
    }
}
