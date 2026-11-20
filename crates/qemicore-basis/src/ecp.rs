//! Validated local ECP building blocks, not a library of physical ECPs.
//!
//! The local operator is `−(Z−Ncore)/r + Σ c r^power exp(−alpha r²)`.
//! Powers here are ACTUAL powers of r, not the shifted n in the widespread
//! `r^(n−2)` file convention (see <https://nwchemgit.github.io/ECP.html>).
//! Only powers −2, −1, 0 and 2 are implemented. [`SemilocalEcp`] adds explicit
//! s/p/d/f angular-channel corrections (l ≤ 3); native evaluation includes exact
//! one-centre integrals, bounded s/p/d multicentre reference quadratures and a
//! general streamed s–f projector evaluator in `qemicore-ints`.
//! Spin-orbit terms are absent; no importer may drop unsupported terms.
//!
//! # Sizes, and why
//!
//! A channel, and the local part, hold at most `MAX_TERMS` (16) Gaussians.
//! The largest def2-ECP channel in the Basis Set Exchange def2-SVP export
//! (I and Xe: the d channel, stored there as `U_d − U_f`) has ten terms, and
//! the cc-pVDZ-PP/cc-pVTZ-PP potentials bundled with PySCF 2.13 have at most
//! six per channel, so sixteen leaves room for difference channels formed by
//! a caller without admitting unbounded input. Projector channels stop at f
//! (`MAX_CHANNEL_L`): the def2-ECPs for Rb–Rn store their highest channel as
//! the local part and need s/p/d projectors only, while the 4d/5p
//! cc-pVnZ-PP potentials carry an explicit f projector. A g projector (the
//! 5d/6p cc-pVnZ-PP potentials, lanthanide ECPs) is refused by name rather
//! than truncated.
//!
//! [`crate::ecp_format`] preserves complete unvalidated models and their basis
//! identities in native `.qecp` text. `.qbas` remains all-electron only.

use qemicore_common::{QError, Result};

/// Highest angular momentum of an explicit semilocal projector channel.
const MAX_CHANNEL_L: u32 = 3;
/// Largest Gaussian term count of the local part or of one channel.
const MAX_TERMS: usize = 16;

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "ecp.local".into(),
        message: message.into(),
    }
}

/// An unnormalized potential term `c r^power exp(−alpha r²)`, in atomic units.
/// These coefficients must never undergo Gaussian basis normalization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianTerm {
    power: i32,
    exponent: f64,
    coefficient: f64,
}

impl GaussianTerm {
    /// Construct a radial Gaussian term using the actual radial power (−2, −1, 0 or 2).
    /// Power −2 is `c exp(−alpha r²)/r²`, integrable in three dimensions.
    /// Power −1 is the screened Coulomb correction `c exp(−alpha r²)/r`.
    /// `exponent` is in Bohr⁻²; `coefficient` is in Ha/Bohr^power.
    ///
    /// # Errors
    /// Refuses unsupported powers, nonpositive/nonfinite exponents and nonfinite coefficients.
    pub fn new(power: i32, exponent: f64, coefficient: f64) -> Result<Self> {
        if !matches!(power, -2 | -1 | 0 | 2) {
            return Err(invalid(
                "only actual radial powers -2, -1, 0 and 2 are implemented; shifted file powers are not accepted",
            ));
        }
        if !exponent.is_finite() || exponent <= 0.0 || !coefficient.is_finite() {
            return Err(invalid(
                "a local Gaussian needs a positive finite exponent and finite coefficient",
            ));
        }
        Ok(Self {
            power,
            exponent,
            coefficient,
        })
    }

    /// Actual radial power, not the shifted ECP file exponent.
    #[must_use]
    pub fn power(self) -> i32 {
        self.power
    }
    /// Gaussian exponent, in Bohr⁻².
    #[must_use]
    pub fn exponent(self) -> f64 {
        self.exponent
    }
    /// Unnormalized potential coefficient, in Ha/Bohr^power.
    #[must_use]
    pub fn coefficient(self) -> f64 {
        self.coefficient
    }
}

/// A purely local model potential with an explicit replaced, paired core.
///
/// This type asserts the operator is local, not that it is a validated physical
/// pseudopotential. Complete registered parameter pairs are available separately
/// through [`crate::ecp_library`]; this type alone does not assert a pairing.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalEcp {
    atomic_number: u32,
    core_electrons: u32,
    terms: Vec<GaussianTerm>,
}

impl LocalEcp {
    /// Build a local model. An empty term list is a bare effective Coulomb core;
    /// zero removed electrons and no terms recover an all-electron centre.
    ///
    /// # Errors
    /// Refuses atomic numbers outside 1..=118, odd cores, cores leaving no
    /// positive effective charge, and more than 16 Gaussian terms.
    pub fn new(atomic_number: u32, core_electrons: u32, terms: Vec<GaussianTerm>) -> Result<Self> {
        if !(1..=118).contains(&atomic_number)
            || core_electrons >= atomic_number
            || !core_electrons.is_multiple_of(2)
            || terms.len() > MAX_TERMS
        {
            return Err(invalid(
                "require Z in 1..=118, an even core smaller than Z, and at most 16 local terms",
            ));
        }
        Ok(Self {
            atomic_number,
            core_electrons,
            terms,
        })
    }
    /// Physical atomic number, unchanged by the core replacement.
    #[must_use]
    pub fn atomic_number(&self) -> u32 {
        self.atomic_number
    }
    /// Number of explicitly removed core electrons.
    #[must_use]
    pub fn core_electrons(&self) -> u32 {
        self.core_electrons
    }
    /// Positive effective nuclear charge `Z − Ncore`.
    #[must_use]
    pub fn effective_charge(&self) -> u32 {
        self.atomic_number - self.core_electrons
    }
    /// Local correction terms, in deterministic input order.
    #[must_use]
    pub fn terms(&self) -> &[GaussianTerm] {
        &self.terms
    }
}

/// A semilocal angular channel `delta U_l(r) Σ_m |lm><lm|`.
///
/// The radial coefficients describe the DIFFERENCE `U_l − U_local`, already
/// formed by the caller. They are neither absolute channel potentials nor
/// normalized radial projectors. All 2l+1 angular components are included.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectorChannel {
    l: u32,
    corrections: Vec<GaussianTerm>,
}

impl ProjectorChannel {
    /// Construct an s, p, d or f channel with raw radial correction terms.
    /// An empty correction list represents a zero channel.
    ///
    /// # Errors
    /// Refuses l>3 (a g or higher projector is not implemented; it is never
    /// folded into the local part) and more than 16 terms. No omitted higher
    /// channel is inferred.
    pub fn new(l: u32, corrections: Vec<GaussianTerm>) -> Result<Self> {
        if l > MAX_CHANNEL_L {
            return Err(QError::InvalidInput {
                field: "ecp.channel".into(),
                message: format!(
                    "a semilocal projector with l={l} is not implemented (s, p, d and f only); \
                     a g or higher channel cannot be dropped or merged into the local part, \
                     so this potential cannot be represented"
                ),
            });
        }
        if corrections.len() > MAX_TERMS {
            return Err(invalid(
                "semilocal channels require l<=3 and at most 16 correction terms",
            ));
        }
        Ok(Self { l, corrections })
    }

    /// Angular momentum of the COMPLETE angular projector (0, 1, 2 or 3).
    #[must_use]
    pub fn l(&self) -> u32 {
        self.l
    }

    /// Raw `U_l − U_local` radial correction terms, in input order.
    #[must_use]
    pub fn corrections(&self) -> &[GaussianTerm] {
        &self.corrections
    }
}

/// Local reference plus explicitly supplied semilocal angular corrections.
///
/// This is not a separable finite-rank radial projector model. No fitted data or
/// physical transferability guarantee is implied. Older bounded evaluators in
/// `qemicore-ints` accept s/p/d channels only and refuse an f channel by name.
#[derive(Debug, Clone, PartialEq)]
pub struct SemilocalEcp {
    local: LocalEcp,
    channels: Vec<ProjectorChannel>,
}

impl SemilocalEcp {
    /// Compose a local reference with zero to four unique channels (s–f).
    /// Channels are canonicalized by l; radial term ordering is retained.
    ///
    /// # Errors
    /// Refuses duplicate angular channels and more than four channels.
    pub fn new(local: LocalEcp, mut channels: Vec<ProjectorChannel>) -> Result<Self> {
        if channels.len() > 4 {
            return Err(invalid(
                "at most four semilocal angular channels (s, p, d, f) are supported",
            ));
        }
        channels.sort_by_key(ProjectorChannel::l);
        if channels.windows(2).any(|p| p[0].l == p[1].l) {
            return Err(invalid("duplicate semilocal angular channel"));
        }
        Ok(Self { local, channels })
    }

    /// Local reference, including physical Z and replaced-core bookkeeping.
    /// Using this alone drops the nonlocal corrections and changes the operator.
    #[must_use]
    pub fn local(&self) -> &LocalEcp {
        &self.local
    }

    /// Angular channels, in canonical ascending-l order.
    #[must_use]
    pub fn channels(&self) -> &[ProjectorChannel] {
        &self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_terms_keep_their_unnormalized_coefficients_and_actual_powers() {
        let term = GaussianTerm::new(2, 0.7, -3.2).unwrap();
        assert_eq!(term.power(), 2);
        assert_eq!(term.exponent().to_bits(), 0.7_f64.to_bits());
        assert_eq!(term.coefficient().to_bits(), (-3.2_f64).to_bits());
        let model = LocalEcp::new(11, 10, vec![term]).unwrap();
        assert_eq!(model.effective_charge(), 1);
        assert_eq!(model.core_electrons(), 10);
        assert_eq!(model.atomic_number(), 11);
        assert_eq!(model.terms(), &[term]);
    }

    #[test]
    fn invalid_or_unimplemented_terms_are_not_silently_reinterpreted() {
        for power in [i32::MIN, -4, -3, 1, 3, 4, i32::MAX] {
            assert!(GaussianTerm::new(power, 1.0, 1.0).is_err());
        }
        for a in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(GaussianTerm::new(0, a, 1.0).is_err());
        }
        assert!(GaussianTerm::new(0, 1.0, f64::NAN).is_err());
        for (z, core) in [(0, 0), (119, 0), (2, 2), (8, 9), (8, 3)] {
            assert!(LocalEcp::new(z, core, vec![]).is_err());
        }
        assert!(LocalEcp::new(8, 2, vec![GaussianTerm::new(0, 1.0, 1.0).unwrap(); 17]).is_err());
        assert_eq!(LocalEcp::new(8, 0, vec![]).unwrap().effective_charge(), 8);
    }

    #[test]
    fn screened_coulomb_uses_a_signed_actual_power_and_raw_amplitude() {
        let term = GaussianTerm::new(-1, 0.7, -3.2).unwrap();
        assert_eq!(term.power(), -1);
        assert_eq!(term.exponent().to_bits(), 0.7_f64.to_bits());
        assert_eq!(term.coefficient().to_bits(), (-3.2_f64).to_bits());
        for exponent in [0.0, -0.1, f64::INFINITY, f64::NAN] {
            assert!(GaussianTerm::new(-1, exponent, 1.0).is_err());
        }
        assert!(GaussianTerm::new(-1, 0.7, f64::INFINITY).is_err());
    }

    #[test]
    fn inverse_square_is_explicit_and_more_singular_powers_are_refused() {
        let term = GaussianTerm::new(-2, 0.7, -3.2).unwrap();
        assert_eq!(term.power(), -2);
        assert_eq!(term.coefficient().to_bits(), (-3.2_f64).to_bits());
        for exponent in [0.0, -0.1, f64::INFINITY, f64::NAN] {
            assert!(GaussianTerm::new(-2, exponent, 1.0).is_err());
        }
        assert!(GaussianTerm::new(-2, 0.7, f64::INFINITY).is_err());
        assert!(GaussianTerm::new(-3, 0.7, 1.0).is_err());
    }

    #[test]
    fn semilocal_channels_are_explicit_unique_and_canonical() {
        let term = GaussianTerm::new(-2, 0.7, -3.2).unwrap();
        let s = ProjectorChannel::new(0, vec![term]).unwrap();
        let d = ProjectorChannel::new(2, vec![]).unwrap();
        let local = LocalEcp::new(11, 10, vec![]).unwrap();
        let model = SemilocalEcp::new(local.clone(), vec![d.clone(), s.clone()]).unwrap();
        assert_eq!(model.channels()[0].l(), 0);
        assert_eq!(model.channels()[0].corrections(), &[term]);
        assert_eq!(model.local().effective_charge(), 1);
        assert_eq!(
            model,
            SemilocalEcp::new(local.clone(), vec![s.clone(), d]).unwrap()
        );
        assert!(SemilocalEcp::new(local.clone(), vec![s.clone(), s.clone()]).is_err());
        assert!(SemilocalEcp::new(local, vec![s; 4]).is_err());
        assert!(ProjectorChannel::new(4, vec![term]).is_err());
        assert!(ProjectorChannel::new(u32::MAX, vec![]).is_err());
        assert!(ProjectorChannel::new(0, vec![term; 17]).is_err());
        assert!(ProjectorChannel::new(3, vec![term; 16]).is_ok());
    }

    #[test]
    fn f_channels_are_accepted_and_g_channels_are_refused_by_name() {
        let term = GaussianTerm::new(0, 18.5, -20.2).unwrap();
        let channels: Vec<_> = (0..=3)
            .rev()
            .map(|l| ProjectorChannel::new(l, vec![term]).unwrap())
            .collect();
        let local = LocalEcp::new(53, 28, vec![]).unwrap();
        let model = SemilocalEcp::new(local.clone(), channels.clone()).unwrap();
        let ls: Vec<_> = model.channels().iter().map(ProjectorChannel::l).collect();
        assert_eq!(ls, [0, 1, 2, 3]);
        let mut five = channels;
        five.push(ProjectorChannel::new(0, vec![]).unwrap());
        assert!(SemilocalEcp::new(local, five).is_err());
        let err = ProjectorChannel::new(4, vec![term]).unwrap_err();
        assert_eq!(err.code(), "INVALID_INPUT");
        assert!(err.to_string().contains("l=4 is not implemented"), "{err}");
    }
}
