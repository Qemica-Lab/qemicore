//! Named variants of the second-order energy: spin-component scaling and
//! energy-gap regularisation.
//!
//! All of them are the MP2 pair sum of [`super`] with a weight on each term,
//! so they cost what MP2 costs and run wherever it runs. None is a silent
//! replacement for MP2: the variant is a separate, named choice, the default
//! is plain MP2, and the result records which one produced its total.
//!
//! # Spin-component scaling
//!
//! ```text
//! E = c_os · E_OS + c_ss · E_SS
//! ```
//!
//! with `E_OS` and `E_SS` the opposite- and same-spin halves MP2 already
//! reports. SCS-MP2 (Grimme 2003) takes `c_os = 6/5`, `c_ss = 1/3`; SOS-MP2
//! (Jung, Lochan, Dutoi and Head-Gordon 2004) takes `c_os = 1.3`, `c_ss = 0`.
//! [`Mp2Variant::Scaled`] takes any pair, which is the second-order term of a
//! double-hybrid functional evaluated on that functional's orbitals.
//!
//! # Regularisation
//!
//! With `Δ = ε_a + ε_b − ε_i − ε_j > 0` each pair term of the plain sum is
//! multiplied by a factor that vanishes as `Δ → 0` and tends to one as
//! `Δ → ∞` (Shee, Loipersberger, Rettig, Lee and Head-Gordon 2021, eqs. 4
//! and 7):
//!
//! ```text
//! κ-MP2   (1 − e^{−κΔ})²
//! σ²-MP2   1 − e^{−σΔ²}
//! ```
//!
//! The factor depends on the pair's gap and on nothing else, so it applies to
//! the spin-summed closed-shell terms exactly as to the spin-orbital ones the
//! paper writes, and both spin components are damped alike.

use qemicore_common::{QError, Result};

#[cfg(test)]
mod tests;

/// Opposite-spin coefficient of SCS-MP2, `6/5`.
///
/// S. Grimme, *J. Chem. Phys.* **118**, 9095 (2003). Checked 2026-11-15
/// against Jung et al. 2004 (below), which restates it: "The scaling
/// parameters used by Grimme are cOS = 6/5 for the OS correlation, and
/// cSS = 1/3 for the SS correlation", and against the TURBOMOLE and Molpro
/// manuals, which give the same pair.
pub const SCS_OPPOSITE_SPIN: f64 = 6.0 / 5.0;

/// Same-spin coefficient of SCS-MP2, `1/3`. Source as [`SCS_OPPOSITE_SPIN`].
pub const SCS_SAME_SPIN: f64 = 1.0 / 3.0;

/// Opposite-spin coefficient of SOS-MP2, `1.3`; the same-spin half is not
/// used at all.
///
/// Y. Jung, R. C. Lochan, A. D. Dutoi and M. Head-Gordon, *J. Chem. Phys.*
/// **121**, 9793 (2004): "The OS scaling factor we employ is cSOS = 1.3"
/// (read 2026-11-15 from the LBNL report of the paper, OSTI 842680).
pub const SOS_OPPOSITE_SPIN: f64 = 1.3;

/// Recommended `κ` for κ-MP2, in inverse Hartree.
///
/// J. Shee, M. Loipersberger, A. Rettig, J. Lee and M. Head-Gordon, *J. Phys.
/// Chem. Lett.* **12** (50), 2021, doi:10.1021/acs.jpclett.1c03468: "we
/// recommend κ = 1.1, σ = 0.4 for σ²MP2, and σ = 0.7 for σMP2" (read
/// 2026-11-15 from the eScholarship copy, item 4fb4h7h6). It is the optimum for the paper's noncovalent and
/// transition-metal sets and is *worse* than plain MP2 for barrier heights
/// and radical stabilisation energies; it is not the `1.45` recommended
/// earlier for orbital-optimised κ-OOMP2.
pub const KAPPA_RECOMMENDED: f64 = 1.1;

/// Recommended `σ` for σ²-MP2, in inverse Hartree squared. Source as
/// [`KAPPA_RECOMMENDED`].
pub const SIGMA_SQUARED_RECOMMENDED: f64 = 0.4;

/// Which second-order energy to assemble from the pair sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mp2Variant {
    /// Conventional MP2: `E_OS + E_SS`.
    Plain,
    /// SCS-MP2: [`SCS_OPPOSITE_SPIN`]` · E_OS + `[`SCS_SAME_SPIN`]` · E_SS`.
    Scs,
    /// SOS-MP2: [`SOS_OPPOSITE_SPIN`]` · E_OS`.
    Sos,
    /// `opposite_spin · E_OS + same_spin · E_SS` with the caller's
    /// coefficients: the perturbative term of a double-hybrid functional, or
    /// a reparameterised SCS. The coefficients are recorded on the result.
    Scaled {
        /// `c_os`.
        opposite_spin: f64,
        /// `c_ss`.
        same_spin: f64,
    },
    /// κ-regularised MP2: every pair term times `(1 − e^{−κΔ})²`.
    Kappa {
        /// `κ` in inverse Hartree; [`KAPPA_RECOMMENDED`] is the published
        /// recommendation.
        kappa: f64,
    },
    /// σ²-regularised MP2: every pair term times `1 − e^{−σΔ²}`.
    SigmaSquared {
        /// `σ` in inverse Hartree squared; [`SIGMA_SQUARED_RECOMMENDED`] is
        /// the published recommendation.
        sigma: f64,
    },
}

// Written out for the reason `Mp2Settings`' is: the method card binds the
// documented default to a literal in this file.
#[allow(clippy::derivable_impls)]
impl Default for Mp2Variant {
    fn default() -> Self {
        Self::Plain // conventional MP2; every other variant is asked for by name
    }
}

/// The unregularised spin components, carried beside a regularised result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinComponents {
    /// Same-spin component of conventional MP2.
    pub same_spin: f64,
    /// Opposite-spin component of conventional MP2.
    pub opposite_spin: f64,
}

impl Mp2Variant {
    /// κ-MP2 at the published recommendation, [`KAPPA_RECOMMENDED`].
    #[must_use]
    pub const fn kappa_recommended() -> Self {
        Self::Kappa {
            kappa: KAPPA_RECOMMENDED,
        }
    }

    /// σ²-MP2 at the published recommendation, [`SIGMA_SQUARED_RECOMMENDED`].
    #[must_use]
    pub const fn sigma_squared_recommended() -> Self {
        Self::SigmaSquared {
            sigma: SIGMA_SQUARED_RECOMMENDED,
        }
    }

    /// The method's name, without its parameters.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Plain => "MP2",
            Self::Scs => "SCS-MP2",
            Self::Sos => "SOS-MP2",
            Self::Scaled { .. } => "scaled MP2",
            Self::Kappa { .. } => "kappa-MP2",
            Self::SigmaSquared { .. } => "sigma2-MP2",
        }
    }

    /// `(c_os, c_ss)`: the coefficients on the opposite- and same-spin
    /// components. `(1, 1)` for plain and for the regularised variants, whose
    /// weight is inside the pair sum.
    #[must_use]
    pub const fn spin_scaling(&self) -> (f64, f64) {
        match *self {
            Self::Plain | Self::Kappa { .. } | Self::SigmaSquared { .. } => (1.0, 1.0),
            Self::Scs => (SCS_OPPOSITE_SPIN, SCS_SAME_SPIN),
            Self::Sos => (SOS_OPPOSITE_SPIN, 0.0),
            Self::Scaled {
                opposite_spin,
                same_spin,
            } => (opposite_spin, same_spin),
        }
    }

    /// Whether the variant weights individual pair terms by their gap, and so
    /// cannot be assembled from the two plain components.
    #[must_use]
    pub const fn is_regularised(&self) -> bool {
        matches!(self, Self::Kappa { .. } | Self::SigmaSquared { .. })
    }

    /// The factor on a pair term whose gap `ε_a + ε_b − ε_i − ε_j` is `gap`
    /// (positive, in Hartree). One for the variants that do not regularise.
    ///
    /// Written with `exp_m1` so that a small `κΔ` keeps its digits.
    #[must_use]
    pub fn damping(&self, gap: f64) -> f64 {
        match *self {
            Self::Kappa { kappa } => {
                let one_minus = -(-kappa * gap).exp_m1();
                one_minus * one_minus
            }
            Self::SigmaSquared { sigma } => -(-sigma * gap * gap).exp_m1(),
            Self::Plain | Self::Scs | Self::Sos | Self::Scaled { .. } => 1.0,
        }
    }

    /// The total from two components and this variant's coefficients.
    ///
    /// Plain (and a regularised variant, whose components arrive already
    /// damped) is the bare sum, so that the default reproduces the number MP2
    /// has always returned to the bit.
    pub(super) fn total(&self, same_spin: f64, opposite_spin: f64) -> f64 {
        match self {
            Self::Plain | Self::Kappa { .. } | Self::SigmaSquared { .. } => {
                same_spin + opposite_spin
            }
            Self::Scs | Self::Sos | Self::Scaled { .. } => {
                let (c_os, c_ss) = self.spin_scaling();
                c_os * opposite_spin + c_ss * same_spin
            }
        }
    }

    /// Refuses parameters no variant is defined for.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a scaling coefficient that is not
    /// finite or is negative, and for a regularisation strength that is not
    /// finite and positive. An infinite `κ` or `σ` *is* plain MP2 and is to be
    /// asked for as [`Self::Plain`]; zero is no correlation at all.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: String| {
            Err(QError::InvalidInput {
                field: "corr.mp2_variant".into(),
                message,
            })
        };
        match *self {
            Self::Plain | Self::Scs | Self::Sos => Ok(()),
            Self::Scaled {
                opposite_spin,
                same_spin,
            } => {
                let ok = |c: f64| c.is_finite() && c >= 0.0;
                if ok(opposite_spin) && ok(same_spin) {
                    Ok(())
                } else {
                    invalid(format!(
                        "spin-component coefficients are finite and not negative; got \
                         c_os = {opposite_spin:e}, c_ss = {same_spin:e}"
                    ))
                }
            }
            Self::Kappa { kappa } => {
                if kappa.is_finite() && kappa > 0.0 {
                    Ok(())
                } else {
                    invalid(format!(
                        "kappa is a finite positive number in inverse Hartree \
                         ({KAPPA_RECOMMENDED} is the published recommendation; plain MP2 \
                         is the limit of large kappa and is its own variant); got {kappa:e}"
                    ))
                }
            }
            Self::SigmaSquared { sigma } => {
                if sigma.is_finite() && sigma > 0.0 {
                    Ok(())
                } else {
                    invalid(format!(
                        "sigma is a finite positive number in inverse Hartree squared \
                         ({SIGMA_SQUARED_RECOMMENDED} is the published recommendation; \
                         plain MP2 is the limit of large sigma and is its own variant); \
                         got {sigma:e}"
                    ))
                }
            }
        }
    }
}
