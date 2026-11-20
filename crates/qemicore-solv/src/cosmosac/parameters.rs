//! The published COSMO-SAC parameter sets, as tabulated by Bell *et al.*
//! (2020, Tables 1 and 2).
//!
//! Every number here was fitted by its authors to σ-profiles from DMol3
//! VWN-BP/DNP conductor surfaces on DMol3's own cavity (Klamt's radii, for
//! example H 1.30, C 2.00 and O 1.72 Å). qemicore's surfaces come from a
//! different level and a different cavity, so these constants are a
//! transfer, not a fit: [`Parameters::sigma_scale`] is the single knob this
//! crate offers to absorb the difference, and the module documentation of
//! [`crate::cosmosac`] says what it is calibrated against.

use qemicore_common::{QError, Result};

/// Which COSMO-SAC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Variant {
    /// Lin and Sandler (2002): one σ-profile, a misfit term and a
    /// threshold hydrogen-bond term.
    Sac2002,
    /// Hsieh, Sandler and Lin (2010): three σ-profiles (non-hydrogen-bonding,
    /// hydroxyl, other donor/acceptor), a temperature-dependent
    /// electrostatic term and pairwise hydrogen-bond constants. The default:
    /// it is the more recent and the better tested of the two.
    #[default]
    Sac2010,
}

/// How raw segment charge densities are averaged before binning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Averaging {
    /// Klamt's averaging (Bell *et al.* eq 3) over the radius `radius`, Å.
    Klamt {
        /// The averaging radius `r_av`, Å.
        radius: f64,
    },
    /// The corrected Lin–Sandler averaging (Bell *et al.* eq 4): radius
    /// `√(a_eff/π)` and the distance scaled by `f_decay` in the exponent.
    Hsieh {
        /// The effective segment area whose radius is the averaging radius,
        /// Å².
        a_eff: f64,
        /// The dimensionless factor on `d²` in the exponent.
        f_decay: f64,
    },
    /// No averaging: the raw densities are binned.
    None,
}

/// One complete COSMO-SAC parameter set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Parameters {
    /// Which model these are for.
    pub variant: Variant,
    /// The effective (standard) segment area `a_eff`, Å²: the number of
    /// segments of a molecule is its area over this.
    pub a_eff: f64,
    /// The standard area `q₀` of the combinatorial term, Å².
    pub q0: f64,
    /// The standard volume `r₀` of the combinatorial term, Å³ (cancels).
    pub r0: f64,
    /// The coordination number `z` of the combinatorial term.
    pub z: f64,
    /// The gas constant in the units of the exchange energies,
    /// kcal mol⁻¹ K⁻¹.
    pub gas_constant: f64,
    /// The σ-averaging of the profile.
    pub averaging: Averaging,
    /// 2002: the misfit constant `α'`, kcal Å⁴ mol⁻¹ e⁻².
    pub alpha_prime: f64,
    /// 2002: the hydrogen-bond constant `c_hb`, kcal Å⁴ mol⁻¹ e⁻².
    pub c_hb: f64,
    /// 2002: the hydrogen-bond threshold `σ_hb`, e/Å².
    pub sigma_hb: f64,
    /// 2010: the constant part `A_ES` of the electrostatic coefficient,
    /// kcal Å⁴ mol⁻¹ e⁻².
    pub a_es: f64,
    /// 2010: the `1/T²` part `B_ES` of the electrostatic coefficient,
    /// kcal Å⁴ K² mol⁻¹ e⁻².
    pub b_es: f64,
    /// 2010: hydroxyl–hydroxyl hydrogen-bond constant, kcal Å⁴ mol⁻¹ e⁻².
    pub c_oh_oh: f64,
    /// 2010: other–other hydrogen-bond constant, kcal Å⁴ mol⁻¹ e⁻².
    pub c_ot_ot: f64,
    /// 2010: hydroxyl–other hydrogen-bond constant, kcal Å⁴ mol⁻¹ e⁻².
    pub c_oh_ot: f64,
    /// 2010: the width `σ₀` of the hydrogen-bonding probability, e/Å².
    pub sigma0: f64,
    /// A factor on every averaged segment charge density before binning.
    /// `1.0` (the default) is the published model; anything else is a
    /// level-transfer calibration of qemicore surfaces to the DMol3
    /// surfaces the constants were fitted on.
    pub sigma_scale: f64,
}

/// The averaging radius of COSMO-SAC 2002 codes (Mullins *et al.*), Å.
pub const SAC2002_AVERAGING_RADIUS: f64 = 0.817_64;

/// The 2010 model's `f_decay` (Bell *et al.* Table 2).
pub const SAC2010_F_DECAY: f64 = 3.57;

/// The σ-scale of [`Parameters::refit_rhf_631g`].
pub const REFIT_RHF_631G_SIGMA_SCALE: f64 = 0.93;

/// The residual `a_eff` of [`Parameters::refit_rhf_631g`], Å².
pub const REFIT_RHF_631G_A_EFF: f64 = 6.75;

/// The 2002 gas constant as printed in Bell *et al.* Table 1.
const R_2002: f64 = 0.001_987;

/// The 2010 gas constant, `k_B N_A / 4184` with the Table 2 constants.
const R_2010: f64 = 1.380_649_03e-23 * 6.022_140_758e23 / 4184.0;

impl Parameters {
    /// The published parameters of `variant` (Bell *et al.* Tables 1–2).
    #[must_use]
    pub fn published(variant: Variant) -> Self {
        match variant {
            Variant::Sac2002 => Self {
                variant,
                a_eff: 7.5,
                q0: 79.53,
                r0: 66.69,
                z: 10.0,
                gas_constant: R_2002,
                averaging: Averaging::Klamt {
                    radius: SAC2002_AVERAGING_RADIUS,
                },
                alpha_prime: 16_466.72,
                c_hb: 85_580.0,
                sigma_hb: 0.0084,
                a_es: 0.0,
                b_es: 0.0,
                c_oh_oh: 0.0,
                c_ot_ot: 0.0,
                c_oh_ot: 0.0,
                sigma0: 0.007,
                sigma_scale: 1.0,
            },
            Variant::Sac2010 => Self {
                variant,
                a_eff: 7.25,
                q0: 79.53,
                r0: 66.69,
                z: 10.0,
                gas_constant: R_2010,
                averaging: Averaging::Hsieh {
                    a_eff: 7.25,
                    f_decay: SAC2010_F_DECAY,
                },
                alpha_prime: 0.0,
                c_hb: 0.0,
                sigma_hb: 0.0,
                a_es: 6525.69,
                b_es: 1.4859e8,
                c_oh_oh: 4013.78,
                c_ot_ot: 932.31,
                c_oh_ot: 3016.43,
                sigma0: 0.007,
                sigma_scale: 1.0,
            },
        }
    }

    /// COSMO-SAC 2010 refitted to qemicore RHF/6-31G conductor surfaces on
    /// the default cavity (1.2 × Bondi, frequency 3): σ-scale
    /// [`REFIT_RHF_631G_SIGMA_SCALE`] and a residual `a_eff` of
    /// [`REFIT_RHF_631G_A_EFF`] Å², every other constant published (the
    /// averaging keeps `a_eff` 7.25 Å²). Opt-in; components must be built
    /// with these parameters too, since the σ-scale acts on the profile.
    ///
    /// Fitted by grid search to the training `log P_ow` of nine H/C/O
    /// molecules of `data/solvation/cosmosac/logp-set.xyz`; on the eight
    /// held-out molecules the RMSE goes from 0.53 (published) to 0.46 log
    /// units, a gain within what eight points can resolve, which is why it
    /// is not the default.
    #[must_use]
    pub fn refit_rhf_631g() -> Self {
        Self {
            a_eff: REFIT_RHF_631G_A_EFF,
            sigma_scale: REFIT_RHF_631G_SIGMA_SCALE,
            ..Self::published(Variant::Sac2010)
        }
    }

    /// Whether this set uses the three-way hydrogen-bond split of the
    /// profile.
    #[must_use]
    pub fn splits_profile(&self) -> bool {
        self.variant == Variant::Sac2010
    }

    /// Refuse a set that cannot give finite activity coefficients.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the first bad constant.
    pub fn validate(&self) -> Result<()> {
        let positive = [
            ("a_eff", self.a_eff),
            ("q0", self.q0),
            ("r0", self.r0),
            ("z", self.z),
            ("gas_constant", self.gas_constant),
            ("sigma0", self.sigma0),
            ("sigma_scale", self.sigma_scale),
        ];
        for (name, value) in positive {
            if !(value.is_finite() && value > 0.0) {
                return Err(bad(name, value, "must be positive and finite"));
            }
        }
        let finite = [
            ("alpha_prime", self.alpha_prime),
            ("c_hb", self.c_hb),
            ("sigma_hb", self.sigma_hb),
            ("a_es", self.a_es),
            ("b_es", self.b_es),
            ("c_oh_oh", self.c_oh_oh),
            ("c_ot_ot", self.c_ot_ot),
            ("c_oh_ot", self.c_oh_ot),
        ];
        for (name, value) in finite {
            if !value.is_finite() {
                return Err(bad(name, value, "must be finite"));
            }
        }
        match self.averaging {
            Averaging::Klamt { radius } if !(radius.is_finite() && radius > 0.0) => Err(bad(
                "averaging.radius",
                radius,
                "must be positive and finite",
            )),
            Averaging::Hsieh { a_eff, f_decay }
                if !(a_eff.is_finite() && a_eff > 0.0 && f_decay.is_finite() && f_decay > 0.0) =>
            {
                Err(bad(
                    "averaging.hsieh",
                    a_eff.min(f_decay),
                    "a_eff and f_decay must be positive and finite",
                ))
            }
            _ => Ok(()),
        }
    }

    /// The exchange energy `ΔW(σ_m, σ_n)/(RT)` between a segment of density
    /// `sm` (e/Å²) of class `tm` and one of `sn` of class `tn`, at `t` K
    /// (Bell *et al.* eqs 29 and 31–33).
    ///
    /// For 2010 the hydrogen-bond constant is taken as symmetric in the two
    /// classes: eq 33 as printed lists only `s = OH, t = OT`, but `ΔW` must
    /// be symmetric for the segment equations to describe a pair energy.
    #[must_use]
    pub fn exchange(&self, sm: f64, tm: Class, sn: f64, tn: Class, t: f64) -> f64 {
        let rt = self.gas_constant * t;
        match self.variant {
            Variant::Sac2002 => {
                let acceptor = sm.max(sn);
                let donor = sm.min(sn);
                let misfit = 0.5 * self.alpha_prime * (sm + sn).powi(2);
                let hb = self.c_hb
                    * (acceptor - self.sigma_hb).max(0.0)
                    * (donor + self.sigma_hb).min(0.0);
                (misfit + hb) / rt
            }
            Variant::Sac2010 => {
                let c_es = self.a_es + self.b_es / (t * t);
                let c_hb = if sm * sn < 0.0 {
                    match (tm, tn) {
                        (Class::Oh, Class::Oh) => self.c_oh_oh,
                        (Class::Ot, Class::Ot) => self.c_ot_ot,
                        (Class::Oh, Class::Ot) | (Class::Ot, Class::Oh) => self.c_oh_ot,
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                (c_es * (sm + sn).powi(2) - c_hb * (sm - sn).powi(2)) / rt
            }
        }
    }
}

impl Default for Parameters {
    fn default() -> Self {
        Self::published(Variant::default())
    }
}

/// The hydrogen-bonding class of a segment (Bell *et al.* section 2.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// Non-hydrogen-bonding.
    Nhb,
    /// A hydroxyl oxygen (σ > 0) or hydroxyl hydrogen (σ < 0).
    Oh,
    /// Any other donor or acceptor: N, F and non-hydroxyl O with σ > 0, and
    /// hydrogens on N or F with σ < 0.
    Ot,
}

impl Class {
    /// The three classes in profile order.
    pub const ALL: [Self; 3] = [Self::Nhb, Self::Oh, Self::Ot];

    /// Index in [`Self::ALL`].
    #[must_use]
    pub fn index(self) -> usize {
        match self {
            Self::Nhb => 0,
            Self::Oh => 1,
            Self::Ot => 2,
        }
    }
}

fn bad(name: &str, value: f64, message: &str) -> QError {
    QError::InvalidInput {
        field: format!("cosmosac.parameters.{name}"),
        message: format!("{message}, got {value}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchange_energies_are_symmetric_and_vanish_for_a_neutral_pair() {
        for variant in [Variant::Sac2002, Variant::Sac2010] {
            let p = Parameters::published(variant);
            p.validate().unwrap();
            for (a, ta, b, tb) in [
                (0.012, Class::Oh, -0.015, Class::Oh),
                (0.01, Class::Ot, -0.012, Class::Oh),
                (0.004, Class::Nhb, -0.02, Class::Ot),
            ] {
                let ab = p.exchange(a, ta, b, tb, 298.15);
                let ba = p.exchange(b, tb, a, ta, 298.15);
                assert!((ab - ba).abs() < 1e-14, "{variant:?}: {ab} vs {ba}");
            }
            assert!(p.exchange(0.0, Class::Nhb, 0.0, Class::Nhb, 298.15).abs() < 1e-15);
        }
        // A strong 2010 hydroxyl pair attracts; a like-signed one repels.
        let p = Parameters::published(Variant::Sac2010);
        assert!(p.exchange(0.015, Class::Oh, -0.015, Class::Oh, 298.15) < 0.0);
        assert!(p.exchange(0.01, Class::Oh, 0.01, Class::Oh, 298.15) > 0.0);
        // The 2010 gas constant is k_B N_A / 4184.
        assert!((R_2010 - 0.001_987_2).abs() < 1e-7);
    }
}
