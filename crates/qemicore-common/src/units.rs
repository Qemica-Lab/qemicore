//! Units.
//!
//! **Atomic units internally, everywhere, non-negotiable.** Newtypes appear only
//! at the API and I/O boundary. Full dimensional typing (`uom`, or
//! `Tensor<Hartree>`) is viral and hurts in hot loops; bare `f64` with no
//! convention produces the class of bug that yields plausible wrong answers.
//! Every production quantum chemistry code takes this middle path.
//!
//! The rule that makes it work: **no public constructor accepts a bare `f64`
//! for a physical quantity.** Conversion lives here and in the I/O layer, and
//! nowhere else.

use serde::{Deserialize, Serialize};

/// Hartree per kcal/mol.
pub const HARTREE_PER_KCAL_MOL: f64 = 1.0 / 627.509_474_063_1;
/// Hartree per kJ/mol.
pub const HARTREE_PER_KJ_MOL: f64 = 1.0 / 2_625.499_639_479_3;
/// Hartree per electronvolt.
pub const HARTREE_PER_EV: f64 = 1.0 / 27.211_386_245_988;
/// Bohr per Angstrom.
pub const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_903;

/// Boltzmann's constant in Hartree per Kelvin.
pub const BOLTZMANN_HARTREE_PER_KELVIN: f64 = 3.166_811_563e-6;

/// A Hartree in Joules (CODATA).
///
/// Kept beside [`METRES_PER_BOHR`] rather than folded into a derived constant,
/// because everything else this file needs from SI is a *product* of these two
/// and arithmetic a reader can check beats a number they must trust. The
/// pressure conversion a partition function needs — Pascals per atomic unit of
/// pressure — is `JOULES_PER_HARTREE / METRES_PER_BOHR³`, and stating it that
/// way makes the recalled quantities two famous base constants instead of one
/// obscure derived one.
pub const JOULES_PER_HARTREE: f64 = 4.359_744_722_207_1e-18;

/// A Bohr in metres (CODATA). See [`JOULES_PER_HARTREE`].
pub const METRES_PER_BOHR: f64 = 5.291_772_109_03e-11;

/// The atomic unit of time, `ħ / E_h`, in femtoseconds (CODATA 2018:
/// `2.418 884 326 5857 × 10⁻¹⁷ s`). One femtosecond is about 41.3 of them.
pub const FS_PER_ATOMIC_TIME: f64 = 0.024_188_843_265_857;

/// Debye per atomic unit of electric dipole moment (`e·a₀`), CODATA 2018.
pub const DEBYE_PER_AU_DIPOLE: f64 = 2.541_746_473;

/// Debye·ångström per atomic unit of quadrupole moment (`e·a₀²`): the dipole
/// conversion times the bohr in ångström. 1 D·Å is also the `10⁻²⁶ esu·cm²`
/// the older literature quotes quadrupoles in.
pub const DEBYE_ANGSTROM_PER_AU_QUADRUPOLE: f64 = DEBYE_PER_AU_DIPOLE / BOHR_PER_ANGSTROM;

/// Debye·ångström² per atomic unit of octupole moment (`e·a₀³`): the dipole
/// conversion times the bohr in ångström, squared. 1 D·Å² is the
/// `10⁻³⁴ esu·cm³` the older literature quotes octupoles in.
pub const DEBYE_ANGSTROM2_PER_AU_OCTUPOLE: f64 =
    DEBYE_PER_AU_DIPOLE / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM);

/// Debye·ångström³ per atomic unit of hexadecapole (`e·a₀⁴`).
pub const DEBYE_ANGSTROM3_PER_AU_HEXADECAPOLE: f64 =
    DEBYE_ANGSTROM2_PER_AU_OCTUPOLE / BOHR_PER_ANGSTROM;

/// The electron mass in kilograms (CODATA).
///
/// Needed only where a quantity is published in SI and has to be brought into
/// atomic units — a moment of inertia in `kg·m²`, for instance. Kept beside the
/// other two base constants for the same reason: the products a caller needs
/// are arithmetic they can check.
pub const KILOGRAMS_PER_ELECTRON_MASS: f64 = 9.109_383_701_5e-31;

/// Speed of light in atomic units, equal to the inverse fine-structure constant.
/// CODATA 2018, consistent with the other base constants in this module:
/// <https://physics.nist.gov/cuu/pdf/wall_2018.pdf>.
pub const SPEED_OF_LIGHT_AU: f64 = 137.035_999_084;

/// Standard pressure, in Pascals: **one bar**, the IUPAC standard state since
/// 1982.
///
/// # The choice is worth a paragraph, because it is invisible and it moves
/// every entropy
///
/// One bar is `100 000 Pa` exactly; one standard atmosphere is `101 325 Pa`.
/// The translational entropy differs between them by `R ln(101325/100000)` =
/// `0.109 J/(mol·K)`, which is `0.0078 kcal/mol` in a free energy at 298 K.
/// Small, systematic, and present in every species — so it survives in a
/// reaction free energy only to the extent the mole numbers do not cancel, and
/// it never shows up as anything but a constant disagreement with a table.
///
/// One bar is chosen because that is what the tables to compare against use:
/// CODATA, NIST-JANAF and every modern compilation report standard entropies at
/// one bar. **Several quantum chemistry programs, Gaussian among them, default
/// to one atmosphere**, so a free energy from this engine and one from such a
/// program differ by exactly that amount unless the pressure is set to match.
///
/// This was found rather than reasoned: argon's entropy came out `154.74`
/// against a published `154.85`, and the `0.11` gap is this constant.
pub const STANDARD_PRESSURE_PASCAL: f64 = 100_000.0;

/// The conventional temperature for a standard-state thermochemical quantity,
/// in Kelvin. A convention, not a constant.
pub const STANDARD_TEMPERATURE_KELVIN: f64 = 298.15;

/// Electron masses per unified atomic mass unit, `m_u / m_e` (CODATA).
///
/// The conversion a vibrational analysis lives or dies by. `qemicore_mol`
/// tabulates masses in `u` because that is how they are published; every
/// eigenvalue of a mass-weighted Hessian is in atomic units, and mixing the two
/// scales every frequency by a factor of 43.
pub const ELECTRON_MASSES_PER_U: f64 = 1_822.888_486_209;

/// Angstrom^4/u per atomic Raman activity in a0^4/m_e. The squared
/// polarizability derivative has four powers of length and inverse mass;
/// converting from electron-mass to u-normal coordinates multiplies by m_u/m_e.
pub const ANGSTROM4_U_PER_AU_RAMAN: f64 = ELECTRON_MASSES_PER_U
    / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM);

/// km/mol per squared dipole derivative in e²/m_e for harmonic IR absorption.
/// N_A e²/(12 epsilon_0 c² m_e), converted from m/mol to km/mol.
/// SI charge, light speed and Avogadro constant are exact; epsilon_0 and m_e
/// use CODATA 2018, consistent with the other base constants here.
pub const KM_MOL_PER_AU_IR: f64 = 6.022_140_76e23 * 1.602_176_634e-19 * 1.602_176_634e-19
    / (12.0
        * 8.854_187_812_8e-12
        * 299_792_458.0
        * 299_792_458.0
        * KILOGRAMS_PER_ELECTRON_MASS
        * 1000.0);

/// A Hartree expressed as a wavenumber, `E_h / (h c)`, in reciprocal centimetres.
///
/// Turns the square root of a mass-weighted Hessian eigenvalue — which is an
/// angular frequency in atomic units — into the cm⁻¹ a chemist reads. The
/// factor is `E_h/(hc)` and not `E_h/ħ`, because a wavenumber is `ω/(2πc)`; the
/// `2π` is the commonest way to be wrong here and it is wrong by a factor of
/// 6.28, which lands an O–H stretch in the far infrared and still looks like a
/// number.
pub const WAVENUMBERS_PER_HARTREE: f64 = 219_474.631_363_20;

/// An energy, stored in Hartree.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(transparent)]
pub struct Energy(f64);

impl Energy {
    /// From Hartree (the internal unit).
    #[must_use]
    pub const fn hartree(value: f64) -> Self {
        Self(value)
    }
    /// From kcal/mol.
    #[must_use]
    pub fn kcal_per_mol(value: f64) -> Self {
        Self(value * HARTREE_PER_KCAL_MOL)
    }
    /// From kJ/mol.
    #[must_use]
    pub fn kj_per_mol(value: f64) -> Self {
        Self(value * HARTREE_PER_KJ_MOL)
    }
    /// From electronvolts.
    #[must_use]
    pub fn electronvolt(value: f64) -> Self {
        Self(value * HARTREE_PER_EV)
    }

    /// In Hartree.
    #[must_use]
    pub const fn as_hartree(self) -> f64 {
        self.0
    }
    /// In kcal/mol.
    #[must_use]
    pub fn as_kcal_per_mol(self) -> f64 {
        self.0 / HARTREE_PER_KCAL_MOL
    }
}

/// Electric charge in units of the positive elementary charge. Negative values
/// describe negative charge, not an electron count. Consumers validate range.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(transparent)]
pub struct Charge(f64);

impl Charge {
    /// From signed elementary-charge units (the atomic unit of charge).
    #[must_use]
    pub const fn elementary(value: f64) -> Self {
        Self(value)
    }
    /// In signed elementary-charge units.
    #[must_use]
    pub const fn as_elementary(self) -> f64 {
        self.0
    }
}

/// An angle, stored in radians. Consumers validate their geometrical domain.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(transparent)]
pub struct Angle(f64);

impl Angle {
    /// From radians.
    #[must_use]
    pub const fn radians(value: f64) -> Self {
        Self(value)
    }
    /// From degrees, converted once at the boundary.
    #[must_use]
    pub fn degrees(value: f64) -> Self {
        Self(value.to_radians())
    }
    /// In radians.
    #[must_use]
    pub const fn as_radians(self) -> f64 {
        self.0
    }
    /// In degrees.
    #[must_use]
    pub fn as_degrees(self) -> f64 {
        self.0.to_degrees()
    }
}

/// A length, stored in Bohr.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(transparent)]
pub struct Length(f64);

impl Length {
    /// From Bohr (the internal unit).
    #[must_use]
    pub const fn bohr(value: f64) -> Self {
        Self(value)
    }
    /// From Angstrom.
    #[must_use]
    pub fn angstrom(value: f64) -> Self {
        Self(value * BOHR_PER_ANGSTROM)
    }
    /// In Bohr.
    #[must_use]
    pub const fn as_bohr(self) -> f64 {
        self.0
    }
    /// In Angstrom.
    #[must_use]
    pub fn as_angstrom(self) -> f64 {
        self.0 / BOHR_PER_ANGSTROM
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chemical_accuracy_round_trips() {
        let e = Energy::kcal_per_mol(1.0);
        assert!((e.as_kcal_per_mol() - 1.0).abs() < 1e-12);
        assert!((e.as_hartree() - 0.001_593_601).abs() < 1e-8);
    }

    #[test]
    fn bond_length_round_trips() {
        let d = Length::angstrom(0.7572);
        assert!((d.as_angstrom() - 0.7572).abs() < 1e-12);
        assert!(d.as_bohr() > 1.4);
    }

    #[test]
    fn signed_charge_preserves_atomic_units_and_serializes_transparently() {
        let q = Charge::elementary(-0.5);
        assert_eq!(q.as_elementary().to_bits(), (-0.5_f64).to_bits());
        assert_eq!(serde_json::to_string(&q).unwrap(), "-0.5");
        assert_eq!(serde_json::from_str::<Charge>("-0.5").unwrap(), q);
    }

    #[test]
    fn angle_conversion_and_serialization_use_radians() {
        let a = Angle::degrees(90.);
        assert_eq!(
            a.as_radians().to_bits(),
            std::f64::consts::FRAC_PI_2.to_bits()
        );
        assert!((a.as_degrees() - 90.).abs() < 1e-12);
        assert_eq!(
            serde_json::from_str::<Angle>(&serde_json::to_string(&a).unwrap()).unwrap(),
            a
        );
    }
}
