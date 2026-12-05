//! The SMD universal solvation model (Marenich, Cramer and Truhlar, J. Phys.
//! Chem. B 113, 6378 (2009)), with the atomic surface tensions of its
//! Supporting Information.
//!
//! # The model (eq 1 and eq 6 of the paper)
//!
//! ```text
//! ΔG_S = ΔG_ENP + G_CDS (+ ΔG_conc)
//! ```
//!
//! - **Bulk electrostatics, `ΔG_ENP`**: a self-consistent reaction field of
//!   the solute's full electron density in a dielectric continuum, solved by
//!   IEF-PCM on a cavity that is the union of spheres of the *intrinsic
//!   Coulomb radii* `ρ_k` (Table 3, SMD(aq) column; oxygen by eq 16), with
//!   solvent radius zero. With the geometry held fixed it is the electronic
//!   polarisation term, the solvated SCF energy less the gas-phase one (eq 4).
//!   [`Smd`] is that reaction field as a [`FockContribution`]; the default
//!   [`Electrostatics::Iefpcm`] is the paper's choice, and
//!   [`Electrostatics::Cpcm`] is offered as the paper's section 7 offers it,
//!   with the deviation stated on every report.
//! - **Cavity–dispersion–solvent structure, `G_CDS`** (eq 6):
//!
//!   ```text
//!   G_CDS = Σ_k σ_k A_k(R, {R_Z + r_s}) + σ^[M] Σ_k A_k(R, {R_Z + r_s})
//!   ```
//!
//!   `A_k` is atom `k`'s solvent-accessible surface area, from spheres of
//!   Bondi's van der Waals radius plus `r_s = 0.4 Å`, computed by
//!   [`crate::sasa`]. `σ_k` is eq 7: a single-element term plus pair terms
//!   that switch on with the distance to neighbouring atoms through a cutoff
//!   tanh, in the per-element forms of the Supporting Information
//!   ([`atomic_surface_tensions`]). Every coefficient is the Table 4 water
//!   column in water and eq 8 (refractive index `n`, Abraham's acidity `α`
//!   and basicity `β`) elsewhere. `σ^[M]` is zero in water and eq 9
//!   elsewhere, from the surface tension `γ`, the aromatic-carbon fraction
//!   `φ`, the electronegative-halogen fraction `ψ` and `β`.
//! - **`ΔG_conc`** is zero: the paper uses 1 mol/L in both phases (text after
//!   eq 1). [`Smd::free_energy`] adds nothing for it.
//!
//! # Where every constant comes from
//!
//! Every number below was transcribed from the paper's PDF or its Supporting
//! Information (three PDFs, "SI Part I–III"), and
//! carries its table, equation or page beside it in the source. Nothing was
//! typed from memory. The ones used:
//!
//! - Intrinsic Coulomb radii: Table 3, column SMD(aq), H C N F Si P S Cl Br.
//! - Oxygen's Coulomb radius: eq 16, `1.52` Å for `α ≥ 0.43`, else
//!   `1.52 + 1.8(0.43 − α)`; Table 3 footnote a says the SMD(aq) and
//!   SMD(DMSO) oxygen entries are this function's values.
//! - Water's `α = 0.82`, for eq 16 in water: Table 2.
//! - CDS radii: Table 3, column Bondi; `r_s = 0.4 Å`: text after eq 6.
//! - Atomic surface tensions `σ̃_Z^[water]`, `σ̃_Z^[n]`, `σ̃_Z^[α]`,
//!   `σ̃_Z^[β]`: Table 4 (blank entries are zero, footnote a).
//! - Molecular surface tension coefficients `σ̃^[γ]`, `σ̃^[φ²]`, `σ̃^[ψ²]`,
//!   `σ̃^[β²]`: Table 5; `γ_0 = 1 cal mol⁻¹ Å⁻²`: text after eq 9.
//! - The per-element forms of eq 7, the cutoff tanh `T` and the nitrogen
//!   exponent 1.3: SI Part III, pp S2–S3. The cutoffs `r_ZZ'` and `Δr_ZZ'`:
//!   SI Part III, p S4, "Table" (pairs it does not list are zero).
//! - Water's dielectric constant 78.36: SI Part II, Table S4 (p S10), for
//!   named water ([`Solvent::named`]).
//! - Every other named solvent's descriptors: the Minnesota Solvent
//!   Descriptor Database, vendored by [`crate::solvents`] (179 solvents; the
//!   database's own preamble says "the SMD model is defined as using these
//!   parameters").
//! - SMD18's Br and I Coulomb radii (2.60 and 2.74 Å) and iodine's Bondi
//!   radius (1.98 Å): Engelage *et al.*, Chem. Eur. J. 24, 15983 (2018),
//!   p 15984 and Table 1; opt-in ([`RadiusTable::Smd18`]).
//!
//! # What is refused, and why
//!
//! - **Elements outside Table 3.** The paper gives Coulomb and Bondi radii for
//!   H, C, N, O, F, Si, P, S, Cl and Br, and for any other element defers to
//!   Bondi's paper or a default of 2.0 Å "in cases where the atomic radius is
//!   not given in Bondi's paper". Which elements those are is not in the
//!   transcribed source, so every element outside the table is refused.
//!   Bromine is carried since the element table reached krypton (2026-10-20):
//!   Table 3 (3.06 Å Coulomb, 1.85 Å Bondi — SMD's own Bondi column, not the
//!   1.83 Å of [`qemicore_mol::radii`]), Table 4 (`−8.72`, `−35.42`), the
//!   single-element form of SI Part III p S3 and its "C, Br" cutoff,
//!   re-read from the PDFs that day. Iodine is admitted only under
//!   the opt-in [`RadiusTable::Smd18`] (2026-11-09), the one source that gives
//!   it every parameter: its own Coulomb radius (2.74 Å), Bondi's 1.98 Å for
//!   the CDS sphere, no Table 4 tension (footnote a: absent parameters are
//!   zero) and the SI's "C, I" cutoff. The 2009 paper's iodine radius was a
//!   placeholder (Engelage *et al.* 2018), so the default refuses iodine.
//! - **Solvents the database does not name.** The paper and its SI give `ε`,
//!   `α` and `β` but not `n`, `γ`, `φ` or `ψ`; those come from the Minnesota
//!   Solvent Descriptor Database ([`crate::solvents`], 179 solvents since
//!   2026-11-09). A name it and the crate's aliases do not know is refused;
//!   such a solvent is given by its [`SolventDescriptors`]. Named water stays
//!   at SI Table S4's 78.36 (the database prints 78.355); [`Solvent::Water`]
//!   still accepts any `ε`.
//!
//! # Deviations from the paper's protocol
//!
//! The paper ran IEF-PCM in Gaussian03 with GEPOL tesserae of average area
//! 0.2 Å². This crate discretises the same union of spheres by the smooth
//! switching/Gaussian icosahedral rule of [`crate::cavity`], forms the
//! IEF-PCM response as [`crate::ief`] describes, and applies no correction
//! for electron density outside the cavity. The CDS areas come from an exact
//! arc-union slicing integral rather than the paper's analytical algorithm
//! (its ref 61); both compute the same geometric quantity. Each report carries
//! the electrostatic deviation as a sentence.
//!
//! # Units
//!
//! Positions are Bohr and energies Hartree, as everywhere. The CDS term is
//! reported in the paper's own units as well — radii in Å, areas in Å²,
//! surface tensions in cal mol⁻¹ Å⁻² — because those are the units its
//! parameters are defined in; the conversion to Hartree uses
//! [`HARTREE_PER_KCAL_MOL`].

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_KCAL_MOL};
use qemicore_common::{QError, Result};
use qemicore_ints::IntegralEngine;
use qemicore_mol::Molecule;
use qemicore_scf::fock::{Contribution, Density, Evaluated, FockContribution};

use crate::cavity::{self, DEFAULT_FREQUENCY, Sphere};
use crate::cpcm::{self, Cpcm, Screening, SoluteCharge, solute_potential};
use crate::ief::{self, IefField};
use crate::potential::{PointPotentials, PotentialStorage, Potentials, bytes_of};
use crate::sasa;

/// Solvent radius `r_s` added to every Bondi radius for the CDS surface, in
/// Å (text after eq 6).
pub const SOLVENT_RADIUS_ANGSTROM: f64 = 0.4;

/// Water's Abraham hydrogen-bond acidity `α` (Table 2), used for oxygen's
/// Coulomb radius by eq 16 when the solvent is water.
pub const WATER_ACIDITY: f64 = 0.82;

/// Water's static dielectric constant in SMD: SI Part II, Table S4 (p S10),
/// row "water".
pub const WATER_DIELECTRIC: f64 = 78.36;

/// Eq 16: oxygen's intrinsic Coulomb radius at and above this acidity, Å.
pub const OXYGEN_RADIUS_ANGSTROM: f64 = 1.52;

/// Eq 16: the acidity at which oxygen's radius stops growing.
pub const OXYGEN_ACIDITY_THRESHOLD: f64 = 0.43;

/// Eq 16: the slope of oxygen's radius below the threshold, Å per unit `α`.
pub const OXYGEN_RADIUS_SLOPE: f64 = 1.8;

/// Table 5: `σ̃^[γ]`, cal mol⁻¹ Å⁻² per unit `γ/γ_0`.
pub const SIGMA_GAMMA: f64 = 0.35;

/// Table 5: `σ̃^[φ²]`, cal mol⁻¹ Å⁻².
pub const SIGMA_PHI2: f64 = -4.19;

/// Table 5: `σ̃^[ψ²]`, cal mol⁻¹ Å⁻².
pub const SIGMA_PSI2: f64 = -6.68;

/// Table 5: `σ̃^[β²]`, cal mol⁻¹ Å⁻².
pub const SIGMA_BETA2: f64 = 0.00;

/// `γ_0 = 1 cal mol⁻¹ Å⁻²` (text after eq 9).
pub const GAMMA_0: f64 = 1.0;

/// The elements SMD's tables cover that this workspace can represent, for
/// messages.
const COVERED: &str = "H, C, N, O, F, Si, P, S, Cl and Br";

/// Intrinsic Coulomb radius `ρ_Z`, Å: Table 3, column SMD(aq). Oxygen is
/// eq 16 and is handled by [`coulomb_radius`].
fn tabulated_coulomb_radius(z: u32) -> Option<f64> {
    match z {
        1 => Some(1.20),  // Table 3, H, SMD(aq)
        6 => Some(1.85),  // Table 3, C, SMD(aq)
        7 => Some(1.89),  // Table 3, N, SMD(aq)
        9 => Some(1.73),  // Table 3, F, SMD(aq)
        14 => Some(2.47), // Table 3, Si, SMD(aq)
        15 => Some(2.12), // Table 3, P, SMD(aq)
        16 => Some(2.49), // Table 3, S, SMD(aq)
        17 => Some(2.38), // Table 3, Cl, SMD(aq)
        35 => Some(3.06), // Table 3, Br, SMD(aq)
        _ => None,
    }
}

/// Bondi's van der Waals radius `R_Z`, Å, as Table 3's Bondi column gives
/// it (bromine 1.85, where [`qemicore_mol::radii`] prints 1.83).
fn tabulated_bondi_radius(z: u32) -> Option<f64> {
    match z {
        1 => Some(1.20),       // Table 3, H, Bondi
        6 => Some(1.70),       // Table 3, C, Bondi
        7 => Some(1.55),       // Table 3, N, Bondi
        8 => Some(1.52),       // Table 3, O, Bondi
        9 => Some(1.47),       // Table 3, F, Bondi
        14 => Some(2.10),      // Table 3, Si, Bondi
        15 | 16 => Some(1.80), // Table 3, P and S, Bondi
        17 => Some(1.75),      // Table 3, Cl, Bondi
        35 => Some(1.85),      // Table 3, Br, Bondi
        _ => None,
    }
}

/// A row of Table 4, in cal mol⁻¹ Å⁻²: `[water, n, α, β]`.
type Tensions = [f64; 4];

/// Table 4, single-element rows `σ̃_Z`. Elements absent here (P, and every
/// blank) have zero surface tension (Table 4, footnote a).
const ATOMIC_TENSIONS: [(u32, Tensions); 9] = [
    (1, [48.69, 0.0, 0.0, 0.0]),        // Table 4, H
    (6, [129.74, 58.10, 48.10, 32.87]), // Table 4, C
    (8, [0.0, -17.56, 193.06, -43.79]), // Table 4, O
    (7, [0.0, 32.62, 0.0, 0.0]),        // Table 4, N
    (9, [38.18, 0.0, 0.0, 0.0]),        // Table 4, F
    (17, [9.82, -24.31, 0.0, 0.0]),     // Table 4, Cl
    (16, [-9.10, -33.17, 0.0, 0.0]),    // Table 4, S
    (14, [0.0, -18.04, 0.0, 0.0]),      // Table 4, Si
    (35, [-8.72, -35.42, 0.0, 0.0]),    // Table 4, Br
];

/// Table 4, pair rows `σ̃_{Z_k Z_k'}`. The SI (Part III, p S2) confirms
/// the row order: `"H, C"` is `σ̃_HC`, the coefficient on a hydrogen atom of
/// its carbon neighbours. Bromine has no pair row.
const SIGMA_HC: Tensions = [-60.77, -36.37, 0.0, 0.0]; // Table 4, "H, C"
const SIGMA_CC: Tensions = [-72.95, -62.05, 0.0, 0.0]; // Table 4, "C, C"
const SIGMA_HO: Tensions = [0.0, -19.39, 0.0, 0.0]; // Table 4, "H, O"
const SIGMA_OC: Tensions = [68.69, -15.70, 95.99, 0.0]; // Table 4, "O, C"
const SIGMA_OO: Tensions = [0.0, 0.0, 0.0, -128.16]; // Table 4, "O, O"
const SIGMA_CN: Tensions = [0.0, -99.76, 152.20, 0.0]; // Table 4, "C, N"
const SIGMA_NC: Tensions = [-48.22, 0.0, -41.00, 0.0]; // Table 4, "N, C"
const SIGMA_NC3: Tensions = [84.10, 0.0, 0.0, 0.0]; // Table 4, "N, C(3)"
const SIGMA_ON: Tensions = [121.98, 0.0, 0.0, 79.13]; // Table 4, "O, N"
const SIGMA_OP: Tensions = [68.85, 0.0, 0.0, 0.0]; // Table 4, "O, P"

/// A cutoff of the switching function: `(r_ZZ', Δr_ZZ')`, in Å.
type Cutoff = (f64, f64);

/// SI Part III, p S4, "Table. Values of r_ZZ' and Δr_ZZ' (Å)".
const CUTOFF_HC: Cutoff = (1.55, 0.3); // SI III Table, "H, C"
const CUTOFF_HO: Cutoff = (1.55, 0.3); // SI III Table, "H, O"
const CUTOFF_CC: Cutoff = (1.84, 0.3); // SI III Table, "C, C"
const CUTOFF_CN: Cutoff = (1.84, 0.3); // SI III Table, "C, N"
const CUTOFF_NC: Cutoff = (1.84, 0.3); // SI III Table, "N, C"
const CUTOFF_NC3: Cutoff = (1.225, 0.065); // SI III Table, "N, C(3)"
const CUTOFF_OC: Cutoff = (1.33, 0.1); // SI III Table, "O, C"
const CUTOFF_ON: Cutoff = (1.5, 0.3); // SI III Table, "O, N"
const CUTOFF_OO: Cutoff = (1.8, 0.3); // SI III Table, "O, O"
const CUTOFF_OP: Cutoff = (2.1, 0.3); // SI III Table, "O, P"

/// The SI III Table's `"C, Z'"` rows, which the nitrogen form's inner sum
/// reads as `r_{C Z_k''}`. Any pair not listed is zero (the Table's footnote
/// a), so its switching function vanishes. `"C, I"` is carried since
/// iodine can be represented under [`RadiusTable::Smd18`] (2026-11-09); no
/// iodine-free molecule reads it.
const CARBON_CUTOFFS: [(u32, Cutoff); 10] = [
    (1, (1.55, 0.3)), // SI III Table, "C, H"
    (6, (1.84, 0.3)), // SI III Table, "C, C"
    (7, (1.84, 0.3)), // SI III Table, "C, N"
    (8, (1.84, 0.3)), // SI III Table, "C, O"
    (9, (1.84, 0.3)), // SI III Table, "C, F"
    (15, (2.2, 0.3)), // SI III Table, "C, P"
    (16, (2.2, 0.3)), // SI III Table, "C, S"
    (17, (2.1, 0.3)), // SI III Table, "C, Cl"
    (35, (2.3, 0.3)), // SI III Table, "C, Br"
    (53, (2.6, 0.3)), // SI III Table, "C, I"
];

/// SMD18's intrinsic Coulomb radius of bromine, Å (Engelage *et al.*,
/// Chem. Eur. J. 24, 15983 (2018), p 15984 and Table 1; the Minnesota
/// group's "New Coulomb radii for Br and I" page). Opt-in through
/// [`RadiusTable::Smd18`]; SMD's own 3.06 Å stays the default.
pub const SMD18_BROMINE_COULOMB_RADIUS: f64 = 2.60;

/// SMD18's intrinsic Coulomb radius of iodine, Å (same sources). The paper
/// took it from SM1 and found it "(fortuitously) optimal".
pub const SMD18_IODINE_COULOMB_RADIUS: f64 = 2.74;

/// Bondi's van der Waals radius of iodine, Å: SMD's CDS radius rule for an
/// element outside Table 3 ("the van der Waals radius of Bondi for those atoms
/// for which Bondi defined radii", section 4 of the paper), with the value
/// Engelage *et al.* (2018, p 15984) print for it, citing Bondi (1964).
pub const IODINE_BONDI_RADIUS: f64 = 1.98;

/// Which set of intrinsic Coulomb radii SMD's electrostatic cavity uses.
///
/// Only bromine and iodine differ. Every CDS parameter is SMD's in both
/// (Engelage *et al.* 2018: "the SMD model with these new Coulomb radii for
/// Br and I and the original values for all other parameters will be called
/// SMD18").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RadiusTable {
    /// Marenich *et al.* (2009) Table 3: Br 3.06 Å; iodine refused, because
    /// the paper names no iodine radius of its own (Engelage *et al.* call the
    /// 2009 iodine value a placeholder) and elements outside Table 3 stay
    /// refused by default. The default.
    #[default]
    Smd2009,
    /// SMD18: Br 2.60 Å and I 2.74 Å Coulomb radii, everything else SMD's.
    /// Iodine is represented: Coulomb radius 2.74 Å, CDS radius Bondi's
    /// 1.98 Å plus `r_s`, no Table 4 surface tension (blank entries and
    /// absent parameters are zero, Table 4 footnote a), and the SI's "C, I"
    /// cutoff in the nitrogen form.
    Smd18,
}

impl RadiusTable {
    /// Name recorded in provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Smd2009 => "smd",
            Self::Smd18 => "smd18",
        }
    }

    /// Whether this table gives element `z` both its radii.
    #[must_use]
    pub fn covers(self, z: u32) -> bool {
        tabulated_bondi_radius(z).is_some() || (self == Self::Smd18 && z == 53)
    }
}

/// The intrinsic Coulomb radius of element `z`, Å, in `table`, for a solvent
/// of acidity `acidity`: [`coulomb_radius`] except for SMD18's bromine and
/// iodine.
///
/// # Errors
/// As [`coulomb_radius`]; under [`RadiusTable::Smd2009`] iodine is refused
/// with a pointer to SMD18.
pub fn coulomb_radius_in(table: RadiusTable, z: u32, acidity: f64) -> Result<f64> {
    match (table, z) {
        (RadiusTable::Smd18, 35 | 53) => {
            // Validate the acidity as the other path does.
            coulomb_radius(1, acidity)?;
            Ok(if z == 35 {
                SMD18_BROMINE_COULOMB_RADIUS
            } else {
                SMD18_IODINE_COULOMB_RADIUS
            })
        }
        _ => coulomb_radius(z, acidity),
    }
}

/// The CDS sphere radius `R_Z + r_s` of element `z`, Å, in `table`:
/// [`cds_radius`], and under SMD18 iodine's Bondi radius plus `r_s`.
///
/// # Errors
/// As [`cds_radius`].
pub fn cds_radius_in(table: RadiusTable, z: u32) -> Result<f64> {
    match (table, z) {
        (RadiusTable::Smd18, 53) => Ok(IODINE_BONDI_RADIUS + SOLVENT_RADIUS_ANGSTROM),
        _ => cds_radius(z),
    }
}

/// The nitrogen form's exponent on its braced sum (SI Part III, p S2).
pub const NITROGEN_EXPONENT: f64 = 1.3;

/// The cutoff tanh of SI Part III, p S3:
/// `T(R, r, Δr) = exp(Δr / (R − Δr − r))` for `R < r + Δr`, else 0.
///
/// `distance`, `radius` and `width` are in Å. The function falls to zero
/// with every derivative at `R = r + Δr`; a pair the SI's table does not list
/// has `r = Δr = 0` and contributes nothing at any distance.
#[must_use]
pub fn cutoff_tanh(distance: f64, radius: f64, width: f64) -> f64 {
    if distance < radius + width {
        (width / (distance - width - radius)).exp()
    } else {
        0.0
    }
}

/// The macroscopic descriptors of a non-aqueous solvent (section 2 of the
/// paper). None has a default: the paper tabulates no solvent's full set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolventDescriptors {
    /// Static dielectric constant `ε`, dimensionless, at least 1.
    pub epsilon: f64,
    /// Refractive index `n` at room temperature, at least 1.
    pub refractive_index: f64,
    /// Abraham's hydrogen-bond acidity `α` (`Σα₂^H`), non-negative.
    pub acidity: f64,
    /// Abraham's hydrogen-bond basicity `β` (`Σβ₂^H`), non-negative.
    pub basicity: f64,
    /// Macroscopic surface tension `γ` at the air/solvent interface at
    /// 298.15 K, in cal mol⁻¹ Å⁻² (1 dyn/cm = 1.43932 cal mol⁻¹ Å⁻², text
    /// after eq 9), non-negative.
    pub surface_tension: f64,
    /// `φ`: fraction of the solvent's atoms that are aromatic carbon, in
    /// `[0, 1]`. The paper says "solvent atoms"; the Minnesota Solvent
    /// Descriptor Database, whose values define SMD, counts non-hydrogen
    /// atoms only (benzene 1.000, toluene 0.857).
    pub aromatic_carbon_fraction: f64,
    /// `ψ`: fraction of the solvent's atoms that are F, Cl or Br, in
    /// `[0, 1]`; non-hydrogen atoms only, as for `φ` (chloroform 0.750).
    pub halogen_fraction: f64,
}

/// The solvent. Water is its own case because the paper gives it its own
/// surface tensions and no molecular term (text after eq 9).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Solvent {
    /// Water, at the given static dielectric constant.
    Water {
        /// Static dielectric constant, at least 1. SMD's own value is
        /// [`WATER_DIELECTRIC`], which [`Solvent::named`] uses.
        epsilon: f64,
    },
    /// Any other solvent, by its descriptors.
    Descriptors(SolventDescriptors),
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

impl Solvent {
    /// A solvent by name or alias, from the Minnesota Solvent Descriptor
    /// Database ([`crate::solvents::lookup`]): water (case, blanks and
    /// punctuation ignored) at [`WATER_DIELECTRIC`], exactly as before the
    /// table, and every other solvent as its seven descriptors.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for a name the database and the
    /// crate's aliases do not know; such a solvent must be given by its
    /// descriptors.
    pub fn named(name: &str) -> Result<Self> {
        crate::solvents::lookup(name).map(crate::solvents::SolventRecord::smd_solvent)
    }

    /// The static dielectric constant.
    #[must_use]
    pub fn epsilon(&self) -> f64 {
        match self {
            Self::Water { epsilon } => *epsilon,
            Self::Descriptors(d) => d.epsilon,
        }
    }

    /// Abraham's acidity `α`: Table 2's 0.82 for water.
    #[must_use]
    pub fn acidity(&self) -> f64 {
        match self {
            Self::Water { .. } => WATER_ACIDITY,
            Self::Descriptors(d) => d.acidity,
        }
    }

    /// Refuse a descriptor outside its physical range.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the first bad descriptor.
    pub fn validate(&self) -> Result<()> {
        let epsilon = self.epsilon();
        if !(epsilon.is_finite() && epsilon >= 1.0) {
            return Err(invalid(
                "solvent.epsilon",
                format!("the dielectric constant must be finite and at least 1, got {epsilon}"),
            ));
        }
        let Self::Descriptors(d) = self else {
            return Ok(());
        };
        let checks: [(&str, f64, f64, f64); 6] = [
            (
                "solvent.refractive_index",
                d.refractive_index,
                1.0,
                f64::INFINITY,
            ),
            ("solvent.acidity", d.acidity, 0.0, f64::INFINITY),
            ("solvent.basicity", d.basicity, 0.0, f64::INFINITY),
            (
                "solvent.surface_tension",
                d.surface_tension,
                0.0,
                f64::INFINITY,
            ),
            (
                "solvent.aromatic_carbon_fraction",
                d.aromatic_carbon_fraction,
                0.0,
                1.0,
            ),
            ("solvent.halogen_fraction", d.halogen_fraction, 0.0, 1.0),
        ];
        for (field, value, low, high) in checks {
            if !(value.is_finite() && value >= low && value <= high) {
                return Err(invalid(
                    field,
                    format!("must be finite and in [{low}, {high}], got {value}"),
                ));
            }
        }
        Ok(())
    }

    /// A Table 4 row's effective coefficient in this solvent: the water
    /// column in water, eq 8 otherwise.
    fn combine(&self, row: &Tensions) -> f64 {
        match self {
            Self::Water { .. } => row[0],
            Self::Descriptors(d) => {
                row[1] * d.refractive_index + row[2] * d.acidity + row[3] * d.basicity
            }
        }
    }

    /// The molecular surface tension `σ^[M]`, cal mol⁻¹ Å⁻²: zero in water,
    /// eq 9 otherwise.
    #[must_use]
    pub fn molecular_surface_tension(&self) -> f64 {
        match self {
            Self::Water { .. } => 0.0,
            Self::Descriptors(d) => {
                SIGMA_GAMMA * (d.surface_tension / GAMMA_0)
                    + SIGMA_PHI2 * d.aromatic_carbon_fraction.powi(2)
                    + SIGMA_PSI2 * d.halogen_fraction.powi(2)
                    + SIGMA_BETA2 * d.basicity.powi(2)
            }
        }
    }

    /// The single-element term `σ̃_Z` of element `z` in this solvent, cal
    /// mol⁻¹ Å⁻²: Table 4 through eq 8, zero for an element with no row. The
    /// whole of `σ_k`, pair terms included, is [`atomic_surface_tensions`].
    #[must_use]
    pub fn atomic_surface_tension(&self, z: u32) -> f64 {
        ATOMIC_TENSIONS
            .iter()
            .find(|(element, _)| *element == z)
            .map_or(0.0, |(_, row)| self.combine(row))
    }
}

fn element_name(z: u32) -> String {
    qemicore_mol::element::symbol(z)
        .map_or_else(|_| format!("Z = {z}"), |s| format!("{s} (Z = {z})"))
}

pub(crate) fn uncovered(index: Option<usize>, z: u32) -> QError {
    let subject = index.map_or_else(
        || format!("SMD for element {}", element_name(z)),
        |index| format!("SMD for atom {index}, {}", element_name(z)),
    );
    QError::Unsupported {
        what: format!(
            "{subject}: Table 3 of Marenich et al. (2009) gives radii for {COVERED} only"
        ),
        hint: Some(if z == 53 {
            "SMD (2009) has no iodine radius of its own; the SMD18 radius table \
             (RadiusTable::Smd18, Engelage et al. 2018) gives iodine all its parameters"
                .into()
        } else {
            "for other elements the paper defers to Bondi's paper or a 2.0 Å default, and which \
             applies is not in the transcribed source; no radius is guessed"
                .into()
        }),
    }
}

/// SMD's intrinsic Coulomb radius of element `z`, in Å, for a solvent of
/// acidity `acidity`: Table 3 (SMD(aq) column), and eq 16 for oxygen.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element Table 3 does not cover
/// and [`QError::InvalidInput`] for a negative or non-finite acidity.
pub fn coulomb_radius(z: u32, acidity: f64) -> Result<f64> {
    if !(acidity.is_finite() && acidity >= 0.0) {
        return Err(invalid(
            "solvent.acidity",
            format!("must be finite and non-negative, got {acidity}"),
        ));
    }
    if z == 8 {
        // Eq 16.
        return Ok(if acidity >= OXYGEN_ACIDITY_THRESHOLD {
            OXYGEN_RADIUS_ANGSTROM
        } else {
            OXYGEN_RADIUS_ANGSTROM + OXYGEN_RADIUS_SLOPE * (OXYGEN_ACIDITY_THRESHOLD - acidity)
        });
    }
    tabulated_coulomb_radius(z).ok_or_else(|| uncovered(None, z))
}

/// The CDS sphere radius `R_Z + r_s` of element `z`, in Å: Table 3's Bondi
/// column plus [`SOLVENT_RADIUS_ANGSTROM`].
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element Table 3 does not cover.
pub fn cds_radius(z: u32) -> Result<f64> {
    tabulated_bondi_radius(z)
        .map(|r| r + SOLVENT_RADIUS_ANGSTROM)
        .ok_or_else(|| uncovered(None, z))
}

/// Refuse every element SMD's tables do not cover, naming the atom.
fn check_elements(mol: &Molecule) -> Result<()> {
    if mol.atoms.is_empty() {
        return Err(invalid("molecule", "SMD needs at least one atom".into()));
    }
    for (index, atom) in mol.atoms.iter().enumerate() {
        if tabulated_bondi_radius(atom.z).is_none() {
            return Err(uncovered(Some(index), atom.z));
        }
    }
    Ok(())
}

/// Eq 7 in the per-element forms of SI Part III, p S2–S3: the atomic
/// surface tension `σ_k` of every atom, cal mol⁻¹ Å⁻², in atom order.
///
/// ```text
/// H: σ̃_H + σ̃_HC Σ_{k'∈C} T(R_kk'; HC) + σ̃_HO Σ_{k'∈O} T(R_kk'; HO)
/// C: σ̃_C + σ̃_CC Σ_{k'∈C, k'≠k} T(R_kk'; CC) + σ̃_CN [Σ_{k'∈N} T(R_kk'; CN)]²
/// N: σ̃_N + σ̃_NC {Σ_{k'∈C} T(R_kk'; NC) [Σ_{k''≠k',k} T(R_k'k''; C Z_k'')]²}^1.3
///        + σ̃_NC(3) Σ_{k'∈C} T(R_kk'; NC(3))
/// O: σ̃_O + σ̃_OC Σ_{k'∈C} T(R_kk'; OC) + σ̃_ON Σ_{k'∈N} T(R_kk'; ON)
///        + σ̃_OO Σ_{k'∈O, k'≠k} T(R_kk'; OO) + σ̃_OP Σ_{k'∈P} T(R_kk'; OP)
/// F, Si, S, Cl, Br: σ̃_Z;   any other element (P included): 0
/// ```
///
/// Every `σ̃` is Table 4 through eq 8, or its water column in water.
#[must_use]
pub fn atomic_surface_tensions(mol: &Molecule, solvent: &Solvent) -> Vec<f64> {
    let n = mol.len();
    let mut distance = vec![0.0; n * n];
    for (k, a) in mol.atoms.iter().enumerate() {
        for (l, b) in mol.atoms.iter().enumerate() {
            let d = ((a.position.x - b.position.x).powi(2)
                + (a.position.y - b.position.y).powi(2)
                + (a.position.z - b.position.z).powi(2))
            .sqrt();
            distance[k * n + l] = d / BOHR_PER_ANGSTROM;
        }
    }
    let r = |k: usize, l: usize| distance[k * n + l];
    // Σ over atoms k' ≠ k of element `z` of T(R_kk'; cutoff).
    let sum = |k: usize, z: u32, cutoff: Cutoff| -> f64 {
        mol.atoms
            .iter()
            .enumerate()
            .filter(|(l, atom)| *l != k && atom.z == z)
            .map(|(l, _)| cutoff_tanh(r(k, l), cutoff.0, cutoff.1))
            .sum()
    };
    let c = |row: &Tensions| solvent.combine(row);
    mol.atoms
        .iter()
        .enumerate()
        .map(|(k, atom)| {
            let own = solvent.atomic_surface_tension(atom.z);
            match atom.z {
                1 => {
                    own + c(&SIGMA_HC) * sum(k, 6, CUTOFF_HC) + c(&SIGMA_HO) * sum(k, 8, CUTOFF_HO)
                }
                6 => {
                    own + c(&SIGMA_CC) * sum(k, 6, CUTOFF_CC)
                        + c(&SIGMA_CN) * sum(k, 7, CUTOFF_CN).powi(2)
                }
                7 => {
                    let mut braced = 0.0;
                    for (carbon, neighbour) in mol.atoms.iter().enumerate() {
                        if carbon == k || neighbour.z != 6 {
                            continue;
                        }
                        let mut inner = 0.0;
                        for (other, far) in mol.atoms.iter().enumerate() {
                            if other == carbon || other == k {
                                continue;
                            }
                            if let Some((_, cutoff)) =
                                CARBON_CUTOFFS.iter().find(|(z, _)| *z == far.z)
                            {
                                inner += cutoff_tanh(r(carbon, other), cutoff.0, cutoff.1);
                            }
                        }
                        braced +=
                            cutoff_tanh(r(k, carbon), CUTOFF_NC.0, CUTOFF_NC.1) * inner * inner;
                    }
                    own + c(&SIGMA_NC) * braced.powf(NITROGEN_EXPONENT)
                        + c(&SIGMA_NC3) * sum(k, 6, CUTOFF_NC3)
                }
                8 => {
                    own + c(&SIGMA_OC) * sum(k, 6, CUTOFF_OC)
                        + c(&SIGMA_ON) * sum(k, 7, CUTOFF_ON)
                        + c(&SIGMA_OO) * sum(k, 8, CUTOFF_OO)
                        + c(&SIGMA_OP) * sum(k, 15, CUTOFF_OP)
                }
                _ => own,
            }
        })
        .collect()
}

/// One atom's share of the CDS term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CdsAtom {
    /// Atomic number.
    pub z: u32,
    /// The SASA sphere radius `R_Z + r_s`, Å.
    pub radius: f64,
    /// Solvent-accessible surface area `A_k`, Å².
    pub area: f64,
    /// Atomic surface tension `σ_k`, cal mol⁻¹ Å⁻².
    pub surface_tension: f64,
    /// `(σ_k + σ^[M]) A_k`, in Hartree: the atom's share of eq 6, the
    /// molecular term apportioned by area.
    pub energy: f64,
}

/// The cavity–dispersion–solvent-structure term, eq 6.
#[derive(Debug, Clone, PartialEq)]
pub struct Cds {
    /// Per atom, in atom order.
    pub atoms: Vec<CdsAtom>,
    /// Molecular surface tension `σ^[M]`, cal mol⁻¹ Å⁻².
    pub molecular_surface_tension: f64,
    /// Total solvent-accessible surface area, Å².
    pub total_area: f64,
    /// `G_CDS`, Hartree.
    pub energy: f64,
}

/// Hartree per cal/mol.
fn hartree_per_cal_mol() -> f64 {
    1e-3 * HARTREE_PER_KCAL_MOL
}

/// The CDS term of `mol` in `solvent`: eq 6, with eq 7 in the SI's forms,
/// eq 8 or the water column, and eq 9.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an invalid solvent or an empty
/// molecule; [`QError::Unsupported`] for an element outside Table 3; the
/// surface-area
/// refusals of [`sasa::exposed_areas`]; [`QError::Cancelled`].
pub fn cds(ctx: &Ctx, mol: &Molecule, solvent: &Solvent, areas: sasa::Settings) -> Result<Cds> {
    ctx.check_cancelled()?;
    solvent.validate()?;
    check_elements(mol)?;
    let tensions = atomic_surface_tensions(mol, solvent);
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .map(|atom| {
            Ok(Sphere {
                centre: [atom.position.x, atom.position.y, atom.position.z],
                radius: cds_radius(atom.z)? * BOHR_PER_ANGSTROM,
            })
        })
        .collect::<Result<_>>()?;
    let exposed = sasa::exposed_areas(ctx, &spheres, areas)?;
    let molecular = solvent.molecular_surface_tension();
    let per_bohr2 = 1.0 / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM);
    let mut atoms = Vec::with_capacity(mol.len());
    let mut total_area = 0.0;
    let mut energy = 0.0;
    for (((atom, sphere), area_bohr2), &tension) in
        mol.atoms.iter().zip(&spheres).zip(&exposed).zip(&tensions)
    {
        let area = area_bohr2 * per_bohr2;
        let share = (tension + molecular) * area * hartree_per_cal_mol();
        atoms.push(CdsAtom {
            z: atom.z,
            radius: sphere.radius / BOHR_PER_ANGSTROM,
            area,
            surface_tension: tension,
            energy: share,
        });
        total_area += area;
        energy += share;
    }
    Ok(Cds {
        atoms,
        molecular_surface_tension: molecular,
        total_area,
        energy,
    })
}

/// The bulk-electrostatic solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Electrostatics {
    /// IEF-PCM, isotropic, as the SMD parameters were fitted with
    /// ([`crate::ief`]).
    Iefpcm,
    /// C-PCM, `(ε − 1)/ε` scaling of the conductor charges, which the paper's
    /// section 7 tests SMD with.
    Cpcm,
}

impl Electrostatics {
    /// Name recorded in provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Iefpcm => "iefpcm",
            Self::Cpcm => "cpcm",
        }
    }

    /// How this differs from the paper's electrostatic protocol, in one
    /// sentence, for the result.
    #[must_use]
    pub fn deviation(self) -> &'static str {
        match self {
            Self::Iefpcm => {
                "IEF-PCM as in the SMD parametrisation, but discretised on this crate's smooth \
                 switching/Gaussian icosahedral surface instead of Gaussian03's GEPOL tesserae \
                 (0.2 Å^2), with the double-layer diagonal from the row-sum identity, a \
                 symmetrised response and no outlying-charge correction"
            }
            Self::Cpcm => {
                "C-PCM ((ε-1)/ε scaling) instead of the IEF-PCM the SMD surface tensions were \
                 fitted with; the paper (section 7) reports typical C-PCM/IEF-PCM differences \
                 below 0.2 kcal/mol for ions and 0.1 kcal/mol for neutrals at ε >= 32, and \
                 below 0.5 kcal/mol for neutrals below ε = 32; also discretised on this crate's \
                 smooth surface with no outlying-charge correction"
            }
        }
    }
}

/// Everything an SMD calculation needs to be told. No `Default`: the solvent
/// has none.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// The solvent.
    pub solvent: Solvent,
    /// The bulk-electrostatic solver.
    pub electrostatics: Electrostatics,
    /// Subdivision frequency of the electrostatic cavity's icosahedral rule.
    pub frequency: u32,
    /// Resolution of the CDS surface areas.
    pub areas: sasa::Settings,
}

impl Settings {
    /// IEF-PCM, the default cavity frequency and the default area resolution,
    /// in `solvent`.
    #[must_use]
    pub fn new(solvent: Solvent) -> Self {
        Self {
            solvent,
            electrostatics: Electrostatics::Iefpcm,
            frequency: DEFAULT_FREQUENCY,
            areas: sasa::Settings::default(),
        }
    }
}

/// The spheres of SMD's electrostatic cavity: one per atom, centred on it, of
/// the intrinsic Coulomb radius in Bohr, in atom order.
///
/// # Errors
/// As [`coulomb_radius`], naming the atom.
pub fn coulomb_spheres(mol: &Molecule, solvent: &Solvent) -> Result<Vec<Sphere>> {
    check_elements(mol)?;
    let acidity = solvent.acidity();
    mol.atoms
        .iter()
        .enumerate()
        .map(|(index, atom)| {
            let radius = coulomb_radius(atom.z, acidity).map_err(|error| match error {
                QError::Unsupported { .. } => uncovered(Some(index), atom.z),
                other => other,
            })?;
            Ok(Sphere {
                centre: [atom.position.x, atom.position.y, atom.position.z],
                radius: radius * BOHR_PER_ANGSTROM,
            })
        })
        .collect()
}

#[derive(Debug)]
struct IefTerm {
    field: IefField,
    potentials: Potentials,
    nuclear: Vec<f64>,
}

impl IefTerm {
    fn polarise(&self, density: &Density<'_>) -> Result<(Vec<f64>, Vec<f64>)> {
        let electrons = match density {
            Density::Restricted(total) => self.potentials.contract_density(total)?,
            Density::Unrestricted { .. } => self.potentials.contract_density(&density.total()?)?,
        };
        let potential: Vec<f64> = self
            .nuclear
            .iter()
            .zip(&electrons)
            .map(|(nuclei, electrons)| nuclei - electrons)
            .collect();
        let charges = self.field.charges(&potential)?;
        Ok((potential, charges))
    }
}

#[derive(Debug)]
enum Field {
    Cpcm(Cpcm),
    Ief(IefTerm),
}

/// The SMD model of one molecule in one basis and one solvent: the bulk
/// electrostatic reaction field, as the SCF's Fock contribution, and the
/// geometry-only CDS term beside it.
///
/// The contribution's energy is the reaction field's alone. `G_CDS` does not
/// depend on the density and is not added to the SCF energy; it is in
/// [`Smd::cds`] and is added by [`Smd::free_energy`].
#[derive(Debug)]
pub struct Smd {
    settings: Settings,
    field: Field,
    cds: Cds,
    solute_charge: f64,
    /// The CDS sphere radii, Bohr, atom order, of a model built with
    /// explicit radii ([`run_with_radii`], and so SMD18 and the element
    /// fallback); `None` for Table 3's own, which [`cds_gradient`] reads.
    cds_radii: Option<Vec<f64>>,
}

/// The state of SMD's reaction field for one density, and its CDS term.
#[derive(Debug, Clone, PartialEq)]
pub struct SmdReport {
    /// The bulk-electrostatic solver used.
    pub electrostatics: Electrostatics,
    /// Its deviation from the paper's protocol, in one sentence.
    pub deviation: &'static str,
    /// Dielectric constant used.
    pub epsilon: f64,
    /// Reaction-field energy `½ Σ q_k V_k`, Hartree: what the SCF energy
    /// contains. Not the electrostatic solvation free energy, which also
    /// carries the cost of polarising the solute (eq 4).
    pub reaction_field_energy: f64,
    /// Sum of the surface charges.
    pub surface_charge: f64,
    /// The solute's net charge.
    pub solute_charge: f64,
    /// `−(ε − 1)/ε` times the solute charge: Gauss's law for a solute wholly
    /// inside the cavity, for both solvers.
    pub ideal_surface_charge: f64,
    /// Electrostatic cavity surface area, Bohr².
    pub cavity_area: f64,
    /// Number of surface elements.
    pub elements: usize,
    /// Surface charges, one per element.
    pub charges: Vec<f64>,
    /// The CDS term.
    pub cds: Cds,
}

/// The SMD solvation free energy, eq 1, at a fixed geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolvationFreeEnergy {
    /// `ΔG_EP`: the solvated SCF energy less the gas-phase one, Hartree.
    pub electrostatic: f64,
    /// `G_CDS`, Hartree.
    pub cds: f64,
    /// `ΔG_S = ΔG_EP + G_CDS` (`ΔG_conc = 0` at 1 mol/L in both phases),
    /// Hartree.
    pub total: f64,
}

/// Prepare SMD for `mol` in `basis`.
///
/// Validates the solvent, refuses what the paper does not define (see the
/// module documentation), computes the CDS term, builds the cavity of
/// intrinsic Coulomb radii and forms the electrostatic response. Nothing
/// here depends on the density.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an invalid solvent or cavity
/// frequency; [`QError::Unsupported`] for an element outside Table 3 or a
/// surface beyond the solver's ceiling; [`QError::MemoryExceeded`] if the response and the
/// potential table do not fit the budget (checked before either is built);
/// [`QError::Cancelled`] on cancellation; and the integral engine's refusals.
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
) -> Result<Smd> {
    let ctx = ctx.child("smd");
    ctx.check_cancelled()?;
    let solvent = settings.solvent;
    // Everything that can be refused from the inputs alone is refused before
    // any surface or integral is paid for.
    solvent.validate()?;
    check_elements(mol)?;
    let cds = cds(&ctx, mol, &solvent, settings.areas)?;
    let spheres = coulomb_spheres(mol, &solvent)?;
    let cavity = cavity::from_spheres(&ctx, &spheres, settings.frequency)?;
    let epsilon = solvent.epsilon();
    let field = match settings.electrostatics {
        Electrostatics::Cpcm => Field::Cpcm(cpcm::on_cavity(
            &ctx,
            mol,
            basis,
            engine,
            cavity,
            epsilon,
            Screening::Cpcm,
        )?),
        Electrostatics::Iefpcm => {
            let k = cavity.len();
            if k > ief::MAX_ELEMENTS {
                return Err(QError::Unsupported {
                    what: format!(
                        "an IEF-PCM response for {k} surface elements (at most {})",
                        ief::MAX_ELEMENTS
                    ),
                    hint: Some("lower Settings::frequency".into()),
                });
            }
            let response = bytes_of(4 * k, k)?;
            let table = PointPotentials::table_bytes(basis.n_functions(), k)?;
            ctx.memory().check(response.saturating_add(table))?;
            let field = IefField::new(&ctx, cavity, epsilon)?;
            let potentials = Potentials::Stored(PointPotentials::build(
                &ctx,
                basis,
                engine,
                field.cavity().positions(),
            )?);
            let nuclei: Vec<SoluteCharge> = mol
                .atoms
                .iter()
                .map(|atom| SoluteCharge {
                    position: [atom.position.x, atom.position.y, atom.position.z],
                    charge: f64::from(atom.z),
                })
                .collect();
            let nuclear = solute_potential(field.cavity().positions(), &nuclei)?;
            Field::Ief(IefTerm {
                field,
                potentials,
                nuclear,
            })
        }
    };
    Ok(Smd {
        settings,
        field,
        cds,
        solute_charge: f64::from(mol.charge),
        cds_radii: None,
    })
}

impl Smd {
    /// The settings it was built with.
    #[must_use]
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The CDS term, eq 6.
    #[must_use]
    pub fn cds(&self) -> &Cds {
        &self.cds
    }

    /// The C-PCM field, when that is the solver, for its analytic
    /// electrostatic gradient ([`Cpcm::gradient`]); `None` for IEF-PCM, which
    /// has none here.
    #[must_use]
    pub fn cpcm(&self) -> Option<&Cpcm> {
        match &self.field {
            Field::Cpcm(field) => Some(field),
            Field::Ief(_) => None,
        }
    }

    /// The reaction field's state for `density`, with the CDS term.
    ///
    /// # Errors
    /// Returns [`QError::Numeric`] if the density does not match the basis,
    /// and [`QError::Cancelled`] on cancellation.
    pub fn report(&self, ctx: &Ctx, density: &Density<'_>) -> Result<SmdReport> {
        ctx.check_cancelled()?;
        let epsilon = self.settings.solvent.epsilon();
        let electrostatics = self.settings.electrostatics;
        let (energy, charges, area, elements) = match &self.field {
            Field::Cpcm(field) => {
                let report = field.report(ctx, density)?;
                (
                    report.reaction_field_energy,
                    report.charges,
                    report.cavity_area,
                    report.elements,
                )
            }
            Field::Ief(term) => {
                let (potential, charges) = term.polarise(density)?;
                let energy = 0.5
                    * charges
                        .iter()
                        .zip(&potential)
                        .map(|(q, v)| q * v)
                        .sum::<f64>();
                (
                    energy,
                    charges,
                    term.field.cavity().area(),
                    term.field.cavity().len(),
                )
            }
        };
        Ok(SmdReport {
            electrostatics,
            deviation: electrostatics.deviation(),
            epsilon,
            reaction_field_energy: energy,
            surface_charge: charges.iter().sum(),
            solute_charge: self.solute_charge,
            ideal_surface_charge: -(epsilon - 1.0) / epsilon * self.solute_charge,
            cavity_area: area,
            elements,
            charges,
            cds: self.cds.clone(),
        })
    }

    /// Eq 1 at fixed geometry, from the converged total energies of the same
    /// method in the gas phase and with this contribution.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if either energy is not finite.
    pub fn free_energy(&self, gas_total: f64, solvated_total: f64) -> Result<SolvationFreeEnergy> {
        if !(gas_total.is_finite() && solvated_total.is_finite()) {
            return Err(invalid(
                "energy",
                format!("both total energies must be finite, got {gas_total} and {solvated_total}"),
            ));
        }
        let electrostatic = solvated_total - gas_total;
        Ok(SolvationFreeEnergy {
            electrostatic,
            cds: self.cds.energy,
            total: electrostatic + self.cds.energy,
        })
    }
}

impl FockContribution for Smd {
    fn name(&self) -> &'static str {
        "smd"
    }

    fn evaluate(&self, ctx: &Ctx, density: &Density<'_>) -> Result<Evaluated> {
        ctx.check_cancelled()?;
        match &self.field {
            Field::Cpcm(field) => field.evaluate(ctx, density),
            Field::Ief(term) => {
                // Vacuum: no Fock term at all, so ε = 1 is the gas phase to
                // the bit, as for C-PCM.
                if term.field.is_vacuum() {
                    return Ok(Evaluated {
                        energy: 0.0,
                        fock: None,
                    });
                }
                let (potential, charges) = term.polarise(density)?;
                let energy = 0.5
                    * charges
                        .iter()
                        .zip(&potential)
                        .map(|(q, v)| q * v)
                        .sum::<f64>();
                let weights: Vec<f64> = charges.iter().map(|q| -q).collect();
                Ok(Evaluated {
                    energy,
                    fock: Some(Contribution::Restricted(
                        term.potentials.contract_weights(&weights)?,
                    )),
                })
            }
        }
    }
}

/// The CDS term with explicit per-atom CDS sphere radii (Bohr, atom order)
/// in place of Table 3's: the path for [`crate::radii`]'s opt-in fallback and
/// for any other radius table. Eq 7's surface tensions are evaluated as in
/// [`cds`]; an element with no Table 4 row has zero surface tension.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for an invalid solvent, an empty molecule
/// or a radius list of the wrong length or with a non-positive entry; the
/// refusals of [`sasa::exposed_areas`]; [`QError::Cancelled`].
pub fn cds_with_radii(
    ctx: &Ctx,
    mol: &Molecule,
    solvent: &Solvent,
    areas: sasa::Settings,
    radii: &[f64],
) -> Result<Cds> {
    ctx.check_cancelled()?;
    solvent.validate()?;
    if mol.atoms.is_empty() || radii.len() != mol.len() {
        return Err(invalid(
            "smd.radii",
            format!(
                "one CDS radius per atom is needed: {} radii for {} atoms",
                radii.len(),
                mol.len()
            ),
        ));
    }
    if radii.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return Err(invalid(
            "smd.radii",
            "every CDS radius must be positive and finite".into(),
        ));
    }
    let tensions = atomic_surface_tensions(mol, solvent);
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .zip(radii)
        .map(|(atom, radius)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: *radius,
        })
        .collect();
    let exposed = sasa::exposed_areas(ctx, &spheres, areas)?;
    let molecular = solvent.molecular_surface_tension();
    let per_bohr2 = 1.0 / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM);
    let mut atoms = Vec::with_capacity(mol.len());
    let mut total_area = 0.0;
    let mut energy = 0.0;
    for (((atom, sphere), area_bohr2), &tension) in
        mol.atoms.iter().zip(&spheres).zip(&exposed).zip(&tensions)
    {
        let area = area_bohr2 * per_bohr2;
        let share = (tension + molecular) * area * hartree_per_cal_mol();
        atoms.push(CdsAtom {
            z: atom.z,
            radius: sphere.radius / BOHR_PER_ANGSTROM,
            area,
            surface_tension: tension,
            energy: share,
        });
        total_area += area;
        energy += share;
    }
    Ok(Cds {
        atoms,
        molecular_surface_tension: molecular,
        total_area,
        energy,
    })
}

/// Prepare SMD for `mol` with explicit per-atom radii (Bohr, atom order):
/// `coulomb` for the electrostatic cavity and `cds` for the CDS surface, in
/// place of Table 3's. With Table 3's radii this is [`run`]; it exists for
/// [`crate::radii`]'s opt-in element fallback, for radius sensitivities by
/// finite differences, and for any other radius table (SMD18, say).
///
/// No element is refused here: the caller chose the radii. An element with no
/// Table 4 row has zero atomic surface tension.
///
/// # Errors
/// As [`run`] and [`cds_with_radii`], with [`QError::InvalidInput`] for a
/// Coulomb radius list of the wrong length.
pub fn run_with_radii(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
    coulomb: &[f64],
    cds: &[f64],
) -> Result<Smd> {
    let ctx = ctx.child("smd");
    ctx.check_cancelled()?;
    let solvent = settings.solvent;
    solvent.validate()?;
    if coulomb.len() != mol.len() {
        return Err(invalid(
            "smd.radii",
            format!(
                "one Coulomb radius per atom is needed: {} radii for {} atoms",
                coulomb.len(),
                mol.len()
            ),
        ));
    }
    let cds_radii = cds.to_vec();
    let cds = cds_with_radii(&ctx, mol, &solvent, settings.areas, cds)?;
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .zip(coulomb)
        .map(|(atom, radius)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: *radius,
        })
        .collect();
    let cavity = cavity::from_spheres(&ctx, &spheres, settings.frequency)?;
    let epsilon = solvent.epsilon();
    let field = match settings.electrostatics {
        Electrostatics::Cpcm => Field::Cpcm(cpcm::on_cavity(
            &ctx,
            mol,
            basis,
            engine,
            cavity,
            epsilon,
            Screening::Cpcm,
        )?),
        Electrostatics::Iefpcm => {
            let k = cavity.len();
            if k > ief::MAX_ELEMENTS {
                return Err(QError::Unsupported {
                    what: format!(
                        "an IEF-PCM response for {k} surface elements (at most {})",
                        ief::MAX_ELEMENTS
                    ),
                    hint: Some("lower Settings::frequency".into()),
                });
            }
            let response = bytes_of(4 * k, k)?;
            let table = PointPotentials::table_bytes(basis.n_functions(), k)?;
            ctx.memory().check(response.saturating_add(table))?;
            let field = IefField::new(&ctx, cavity, epsilon)?;
            let potentials = Potentials::Stored(PointPotentials::build(
                &ctx,
                basis,
                engine,
                field.cavity().positions(),
            )?);
            let nuclei: Vec<SoluteCharge> = mol
                .atoms
                .iter()
                .map(|atom| SoluteCharge {
                    position: [atom.position.x, atom.position.y, atom.position.z],
                    charge: f64::from(atom.z),
                })
                .collect();
            let nuclear = solute_potential(field.cavity().positions(), &nuclei)?;
            Field::Ief(IefTerm {
                field,
                potentials,
                nuclear,
            })
        }
    };
    Ok(Smd {
        settings,
        field,
        cds,
        solute_charge: f64::from(mol.charge),
        cds_radii: Some(cds_radii),
    })
}

/// The radii of every atom of `mol` in `table`, in Bohr and atom order:
/// `(coulomb, cds)`. Refuses an element the table does not cover, naming the
/// atom.
fn table_radii(
    mol: &Molecule,
    solvent: &Solvent,
    table: RadiusTable,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if mol.atoms.is_empty() {
        return Err(invalid("molecule", "SMD needs at least one atom".into()));
    }
    let acidity = solvent.acidity();
    let mut coulomb = Vec::with_capacity(mol.len());
    let mut cds = Vec::with_capacity(mol.len());
    for (index, atom) in mol.atoms.iter().enumerate() {
        if !table.covers(atom.z) {
            return Err(uncovered(Some(index), atom.z));
        }
        coulomb.push(coulomb_radius_in(table, atom.z, acidity)? * BOHR_PER_ANGSTROM);
        cds.push(cds_radius_in(table, atom.z)? * BOHR_PER_ANGSTROM);
    }
    Ok((coulomb, cds))
}

/// The CDS term in `table`'s radii: [`cds`] under
/// [`RadiusTable::Smd2009`], and with iodine admitted under
/// [`RadiusTable::Smd18`] (the CDS radii of the two tables differ only by
/// iodine's existence).
///
/// # Errors
/// As [`cds`], with the table's own coverage.
pub fn cds_in(
    ctx: &Ctx,
    mol: &Molecule,
    solvent: &Solvent,
    areas: sasa::Settings,
    table: RadiusTable,
) -> Result<Cds> {
    if table == RadiusTable::Smd2009 {
        return cds(ctx, mol, solvent, areas);
    }
    solvent.validate()?;
    let (_, radii) = table_radii(mol, solvent, table)?;
    cds_with_radii(ctx, mol, solvent, areas, &radii)
}

/// Prepare SMD for `mol` with the Coulomb radii of `table`.
///
/// [`RadiusTable::Smd2009`] is [`run`] itself, to the bit. Under
/// [`RadiusTable::Smd18`] bromine's and iodine's Coulomb spheres take
/// SMD18's radii and every other atom's radii are [`run`]'s; the model is
/// then [`run_with_radii`] on those radii.
///
/// # Errors
/// As [`run`], with the table's own element coverage.
pub fn run_with_table(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
    table: RadiusTable,
) -> Result<Smd> {
    if table == RadiusTable::Smd2009 {
        return run(ctx, mol, basis, engine, settings);
    }
    settings.solvent.validate()?;
    let (coulomb, cds) = table_radii(mol, &settings.solvent, table)?;
    run_with_radii(ctx, mol, basis, engine, settings, &coulomb, &cds)
}

/// `dT/dR` of [`cutoff_tanh`], in Å⁻¹: `−T Δr/(R − Δr − r)²` inside the
/// cutoff, zero outside, where `T` and all its derivatives vanish.
fn cutoff_tanh_slope(distance: f64, radius: f64, width: f64) -> f64 {
    if distance < radius + width {
        let gap = distance - width - radius;
        -cutoff_tanh(distance, radius, width) * width / (gap * gap)
    } else {
        0.0
    }
}

/// `Σ_k w_k ∂σ_k/∂R`, in cal mol⁻¹ Å⁻² per Bohr per unit weight, atom by
/// atom: the derivative of eq 7 in the forms of [`atomic_surface_tensions`]
/// through the interatomic distances of its cutoff tanh functions, the
/// squared C–N sum and the nested N–C form raised to the power 1.3 included.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per element form of eq 7, mirroring atomic_surface_tensions"
)]
fn tension_gradient(mol: &Molecule, solvent: &Solvent, weights: &[f64]) -> Vec<[f64; 3]> {
    let n = mol.len();
    let position = |k: usize| {
        let p = mol.atoms[k].position;
        [p.x, p.y, p.z]
    };
    // Distance in Å, and the unit vector from l to k.
    let geometry = |k: usize, l: usize| {
        let (a, b) = (position(k), position(l));
        let delta = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let bohr = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        (
            bohr / BOHR_PER_ANGSTROM,
            [delta[0] / bohr, delta[1] / bohr, delta[2] / bohr],
        )
    };
    let tanh =
        |k: usize, l: usize, cutoff: Cutoff| cutoff_tanh(geometry(k, l).0, cutoff.0, cutoff.1);
    let mut out = vec![[0.0; 3]; n];
    // Add `coefficient · dT(R_kl)/dR · ∂R_kl/∂R` to both atoms.
    let pair = |out: &mut Vec<[f64; 3]>, k: usize, l: usize, cutoff: Cutoff, coefficient: f64| {
        let (distance, unit) = geometry(k, l);
        let slope =
            coefficient * cutoff_tanh_slope(distance, cutoff.0, cutoff.1) / BOHR_PER_ANGSTROM;
        if slope == 0.0 {
            return;
        }
        for axis in 0..3 {
            out[k][axis] += slope * unit[axis];
            out[l][axis] -= slope * unit[axis];
        }
    };
    let c = |row: &Tensions| solvent.combine(row);
    // Atoms of element `z` other than `k`.
    let of = |k: usize, z: u32| -> Vec<usize> {
        (0..n).filter(|&l| l != k && mol.atoms[l].z == z).collect()
    };
    for (k, atom) in mol.atoms.iter().enumerate() {
        let weight = weights[k];
        if weight == 0.0 {
            continue;
        }
        match atom.z {
            1 => {
                for l in of(k, 6) {
                    pair(&mut out, k, l, CUTOFF_HC, weight * c(&SIGMA_HC));
                }
                for l in of(k, 8) {
                    pair(&mut out, k, l, CUTOFF_HO, weight * c(&SIGMA_HO));
                }
            }
            6 => {
                for l in of(k, 6) {
                    pair(&mut out, k, l, CUTOFF_CC, weight * c(&SIGMA_CC));
                }
                let nitrogens = of(k, 7);
                let sum: f64 = nitrogens.iter().map(|&l| tanh(k, l, CUTOFF_CN)).sum();
                for l in nitrogens {
                    pair(&mut out, k, l, CUTOFF_CN, weight * c(&SIGMA_CN) * 2.0 * sum);
                }
            }
            7 => {
                // B = Σ_c T(R_kc; NC) I_c², I_c = Σ_o T(R_co; C Z_o).
                let carbons = of(k, 6);
                let inner = |carbon: usize| -> Vec<(usize, Cutoff)> {
                    (0..n)
                        .filter(|&other| other != carbon && other != k)
                        .filter_map(|other| {
                            CARBON_CUTOFFS
                                .iter()
                                .find(|(z, _)| *z == mol.atoms[other].z)
                                .map(|(_, cutoff)| (other, *cutoff))
                        })
                        .collect()
                };
                let mut braced = 0.0;
                let mut parts = Vec::with_capacity(carbons.len());
                for &carbon in &carbons {
                    let terms = inner(carbon);
                    let sum: f64 = terms
                        .iter()
                        .map(|&(other, cutoff)| tanh(carbon, other, cutoff))
                        .sum();
                    let outer = tanh(k, carbon, CUTOFF_NC);
                    braced += outer * sum * sum;
                    parts.push((carbon, terms, sum, outer));
                }
                if braced > 0.0 {
                    let factor = weight
                        * c(&SIGMA_NC)
                        * NITROGEN_EXPONENT
                        * braced.powf(NITROGEN_EXPONENT - 1.0);
                    for (carbon, terms, sum, outer) in parts {
                        pair(&mut out, k, carbon, CUTOFF_NC, factor * sum * sum);
                        for (other, cutoff) in terms {
                            pair(&mut out, carbon, other, cutoff, factor * outer * 2.0 * sum);
                        }
                    }
                }
                for l in carbons {
                    pair(&mut out, k, l, CUTOFF_NC3, weight * c(&SIGMA_NC3));
                }
            }
            8 => {
                for (z, cutoff, row) in [
                    (6, CUTOFF_OC, &SIGMA_OC),
                    (7, CUTOFF_ON, &SIGMA_ON),
                    (8, CUTOFF_OO, &SIGMA_OO),
                    (15, CUTOFF_OP, &SIGMA_OP),
                ] {
                    for l in of(k, z) {
                        pair(&mut out, k, l, cutoff, weight * c(row));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// The analytic nuclear gradient of `G_CDS` (eq 6), Hartree per Bohr, in
/// atom order:
///
/// ```text
/// ∂G_CDS/∂R = Σ_k (σ_k + σ^[M]) ∂A_k/∂R + Σ_k A_k ∂σ_k/∂R
/// ```
///
/// the first from [`sasa::exposed_area_gradient`] on the CDS spheres, the
/// second from the cutoff tanh functions of eq 7. It is the derivative of
/// the exact solvent-accessible areas; the energy [`cds`] integrates those
/// areas by slices, and the two agree to that quadrature's error (measured
/// in the tests). The SI's cutoff tanh has every derivative zero at its
/// cutoff, so the term is smooth where a pair enters or leaves range.
///
/// # Errors
/// As [`cds`].
pub fn cds_gradient(
    ctx: &Ctx,
    mol: &Molecule,
    solvent: &Solvent,
    areas: sasa::Settings,
) -> Result<Vec<[f64; 3]>> {
    ctx.check_cancelled()?;
    solvent.validate()?;
    check_elements(mol)?;
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .map(|atom| {
            Ok(Sphere {
                centre: [atom.position.x, atom.position.y, atom.position.z],
                radius: cds_radius(atom.z)? * BOHR_PER_ANGSTROM,
            })
        })
        .collect::<Result<_>>()?;
    cds_gradient_on(ctx, mol, solvent, areas, &spheres)
}

/// [`cds_gradient`] with explicit per-atom CDS sphere radii (Bohr, atom
/// order): the derivative of [`cds_with_radii`], and so of every model
/// [`run_with_radii`] builds (SMD18's table, the element fallback). An
/// element with no Table 4 row has zero surface tension, as in the energy.
///
/// # Errors
/// As [`cds_with_radii`].
pub fn cds_gradient_with_radii(
    ctx: &Ctx,
    mol: &Molecule,
    solvent: &Solvent,
    areas: sasa::Settings,
    radii: &[f64],
) -> Result<Vec<[f64; 3]>> {
    ctx.check_cancelled()?;
    solvent.validate()?;
    if mol.atoms.is_empty() || radii.len() != mol.len() {
        return Err(invalid(
            "smd.radii",
            format!(
                "one CDS radius per atom is needed: {} radii for {} atoms",
                radii.len(),
                mol.len()
            ),
        ));
    }
    if radii.iter().any(|r| !(r.is_finite() && *r > 0.0)) {
        return Err(invalid(
            "smd.radii",
            "every CDS radius must be positive and finite".into(),
        ));
    }
    let spheres: Vec<Sphere> = mol
        .atoms
        .iter()
        .zip(radii)
        .map(|(atom, radius)| Sphere {
            centre: [atom.position.x, atom.position.y, atom.position.z],
            radius: *radius,
        })
        .collect();
    cds_gradient_on(ctx, mol, solvent, areas, &spheres)
}

/// The CDS gradient on given CDS spheres, one per atom in atom order.
fn cds_gradient_on(
    ctx: &Ctx,
    mol: &Molecule,
    solvent: &Solvent,
    areas: sasa::Settings,
    spheres: &[Sphere],
) -> Result<Vec<[f64; 3]>> {
    let tensions = atomic_surface_tensions(mol, solvent);
    let exposed = sasa::exposed_areas(ctx, spheres, areas)?;
    let molecular = solvent.molecular_surface_tension();
    let per_bohr2 = 1.0 / (BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM);
    let unit = hartree_per_cal_mol();
    // Area term: the areas are Bohr² in the sphere's own units, converted.
    let weights: Vec<f64> = tensions
        .iter()
        .map(|tension| (tension + molecular) * per_bohr2 * unit)
        .collect();
    let mut out = sasa::exposed_area_gradient(ctx, spheres, &weights)?;
    // Tension term, weighted by the areas in Å².
    let area_weights: Vec<f64> = exposed.iter().map(|a| a * per_bohr2 * unit).collect();
    for (row, extra) in out
        .iter_mut()
        .zip(tension_gradient(mol, solvent, &area_weights))
    {
        for axis in 0..3 {
            row[axis] += extra[axis];
        }
    }
    Ok(out)
}

/// The nuclear gradient of an SMD free energy and its parts, Hartree per
/// Bohr, atom order: each is `dE/dR`, not a force.
#[derive(Debug, Clone, PartialEq)]
pub struct SmdGradient {
    /// The bulk-electrostatic reaction field's explicit derivative at fixed
    /// density.
    pub electrostatic: Vec<[f64; 3]>,
    /// `∂G_CDS/∂R` ([`cds_gradient`]).
    pub cds: Vec<[f64; 3]>,
    /// `electrostatic + cds`: what is added to the SCF gradient expression on
    /// the solvated density.
    pub total: Vec<[f64; 3]>,
}

impl Smd {
    /// The explicit nuclear gradient of the SMD environment at `density`:
    /// the reaction field's derivative at fixed density plus `∂G_CDS/∂R`.
    ///
    /// Added to the SCF gradient expression on the density converged with
    /// this contribution ([`crate::gradient::run`] with
    /// [`crate::gradient::Environment::Smd`]), it is the gradient of the
    /// solvated SCF energy plus `G_CDS` — the surface an SMD geometry
    /// optimisation walks on, `ΔG_S` plus the gas-phase energy at each
    /// geometry. For IEF-PCM the reaction-field part is
    /// `Σ_k q_k ∂V_k + ½ Vᵀ ∂Q V` ([`IefField`]'s documentation derives
    /// `∂Q`); for C-PCM it is [`Cpcm::gradient`]. The CDS part is
    /// [`cds_gradient`] on Table 3's radii, or [`cds_gradient_with_radii`]
    /// on the radii a model built by [`run_with_radii`] carries (SMD18's
    /// table, the element fallback), so the gradient is always that of the
    /// model's own `G_CDS`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if `mol` is not the molecule the
    /// model was built for; as [`Cpcm::gradient`] and [`cds_gradient`]
    /// otherwise.
    pub fn gradient(
        &self,
        ctx: &Ctx,
        mol: &Molecule,
        basis: &BasisSet,
        density: &Density<'_>,
    ) -> Result<SmdGradient> {
        let ctx = ctx.child("smd-gradient");
        ctx.check_cancelled()?;
        let electrostatic = match &self.field {
            Field::Cpcm(field) => field.gradient(&ctx, mol, basis, density)?,
            Field::Ief(term) => {
                let cavity = term.field.cavity();
                check_centres(mol, cavity.spheres())?;
                let mut out = vec![[0.0; 3]; mol.len()];
                if !term.field.is_vacuum() {
                    let (potential, charges) = term.polarise(density)?;
                    cpcm::potential_gradient(
                        &ctx,
                        mol,
                        basis,
                        &density.total()?,
                        cavity.positions(),
                        cavity.owners(),
                        &charges,
                        &mut out,
                    )?;
                    term.field.response_gradient(&ctx, &potential, &mut out)?;
                }
                out
            }
        };
        let cds = match &self.cds_radii {
            None => cds_gradient(&ctx, mol, &self.settings.solvent, self.settings.areas)?,
            Some(radii) => cds_gradient_with_radii(
                &ctx,
                mol,
                &self.settings.solvent,
                self.settings.areas,
                radii,
            )?,
        };
        let total = electrostatic
            .iter()
            .zip(&cds)
            .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
            .collect();
        Ok(SmdGradient {
            electrostatic,
            cds,
            total,
        })
    }

    /// The iterative-solver statistics of the reaction field at `density`;
    /// `None` on a dense path.
    ///
    /// # Errors
    /// As [`Smd::report`], and [`QError::Numeric`] without convergence.
    pub fn solver_stats(
        &self,
        ctx: &Ctx,
        density: &Density<'_>,
    ) -> Result<Option<crate::krylov::SolveStats>> {
        match &self.field {
            Field::Cpcm(field) => field.solver_stats(ctx, density),
            Field::Ief(term) => {
                ctx.check_cancelled()?;
                let (potential, _) = term.polarise(density)?;
                Ok(term.field.solve(&potential)?.1)
            }
        }
    }
}

/// Refuse a molecule whose atoms are not, bit for bit, the centres of the
/// spheres the reaction field was built on.
fn check_centres(mol: &Molecule, spheres: &[Sphere]) -> Result<()> {
    if spheres.len() != mol.len() {
        return Err(invalid(
            "molecule",
            format!(
                "the reaction field was built on {} spheres and the molecule has {} atoms; a \
                 gradient needs the molecule the field was built for",
                spheres.len(),
                mol.len()
            ),
        ));
    }
    for (index, (atom, sphere)) in mol.atoms.iter().zip(spheres).enumerate() {
        let at = [atom.position.x, atom.position.y, atom.position.z];
        if at
            .iter()
            .zip(&sphere.centre)
            .any(|(a, c)| a.to_bits() != c.to_bits())
        {
            return Err(invalid(
                "molecule",
                format!(
                    "atom {index} is not at the centre of the sphere the field was built on; \
                     rebuild the model at this geometry"
                ),
            ));
        }
    }
    Ok(())
}

/// Prepare SMD for `mol` in `basis` with the electrostatic solver's options
/// ([`ief::Options`]): the surface solver ([`crate::krylov::Solver`]) and,
/// for IEF-PCM, the double layer's diagonal ([`ief::Diagonal`]).
///
/// [`ief::Options::default`] is [`run`]. The iterative solvers lift the
/// dense ceilings ([`ief::MAX_ELEMENTS`] for IEF-PCM,
/// [`crate::cavity::MAX_SURFACE_ELEMENTS`] for C-PCM) up to
/// [`crate::krylov::MAX_ELEMENTS`] elements; with the default diagonal,
/// [`crate::krylov::Solver::Automatic`] is [`run`] to the bit wherever [`run`]
/// would not refuse. The diagonal does not apply to C-PCM electrostatics,
/// which has no double layer. The response (or the solver's `O(K)`
/// workspace) and the potential table are quoted against the budget before
/// either is built.
///
/// # Errors
/// As [`run`], with the iterative ceiling for an iterative solver.
pub fn run_with_options(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
    options: ief::Options,
) -> Result<Smd> {
    run_with_storage(
        ctx,
        mol,
        basis,
        engine,
        settings,
        options,
        PotentialStorage::Stored,
    )
}

/// [`run_with_options`] with the potential integrals stored or not
/// ([`PotentialStorage`]).
///
/// With the default options and a stored table this is [`run`], call for
/// call.
///
/// # Errors
/// As [`run_with_options`].
pub fn run_with_storage(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: Settings,
    options: ief::Options,
    storage: PotentialStorage,
) -> Result<Smd> {
    use crate::krylov::Solver;
    if options == ief::Options::default() && storage == PotentialStorage::Stored {
        return run(ctx, mol, basis, engine, settings);
    }
    let ctx = ctx.child("smd");
    ctx.check_cancelled()?;
    let solvent = settings.solvent;
    solvent.validate()?;
    check_elements(mol)?;
    let cds = cds(&ctx, mol, &solvent, settings.areas)?;
    let spheres = coulomb_spheres(mol, &solvent)?;
    let limit = match options.solver {
        Solver::Dense => crate::cavity::MAX_SURFACE_ELEMENTS,
        Solver::Krylov(_) | Solver::Automatic(_) => crate::krylov::MAX_ELEMENTS,
    };
    let cavity = cavity::from_spheres_up_to(&ctx, &spheres, settings.frequency, limit)?;
    let epsilon = solvent.epsilon();
    let k = cavity.len();
    let field = match settings.electrostatics {
        Electrostatics::Cpcm => Field::Cpcm(cpcm::on_cavity_with_storage(
            &ctx,
            mol,
            basis,
            engine,
            cavity,
            (epsilon, Screening::Cpcm),
            options.solver,
            storage,
        )?),
        Electrostatics::Iefpcm => {
            let dense = match options.solver {
                Solver::Dense => true,
                Solver::Automatic(_) => k <= ief::MAX_ELEMENTS,
                Solver::Krylov(_) => false,
            };
            let response = match options.solver {
                _ if dense => {
                    if k > ief::MAX_ELEMENTS {
                        return Err(QError::Unsupported {
                            what: format!(
                                "an IEF-PCM response for {k} surface elements (at most {})",
                                ief::MAX_ELEMENTS
                            ),
                            hint: Some(
                                "lower Settings::frequency or choose an iterative solver".into(),
                            ),
                        });
                    }
                    bytes_of(4 * k, k)?
                }
                Solver::Krylov(s) | Solver::Automatic(s) => {
                    s.workspace_bytes(k)?.saturating_add(bytes_of(3, k)?)
                }
                Solver::Dense => 0,
            };
            let table = Potentials::bytes(storage, basis, k)?;
            ctx.memory().check(response.saturating_add(table))?;
            let field = IefField::with_options(&ctx, cavity, epsilon, options)?;
            let potentials =
                Potentials::build(&ctx, basis, engine, field.cavity().positions(), storage)?;
            let nuclei: Vec<SoluteCharge> = mol
                .atoms
                .iter()
                .map(|atom| SoluteCharge {
                    position: [atom.position.x, atom.position.y, atom.position.z],
                    charge: f64::from(atom.z),
                })
                .collect();
            let nuclear = solute_potential(field.cavity().positions(), &nuclei)?;
            Field::Ief(IefTerm {
                field,
                potentials,
                nuclear,
            })
        }
    };
    Ok(Smd {
        settings,
        field,
        cds,
        solute_charge: f64::from(mol.charge),
        cds_radii: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eq_16_reproduces_both_oxygen_entries_of_table_3() {
        // Table 3: SMD(aq) O = 1.52 (water, α = 0.82 by Table 2) and
        // SMD(DMSO) O = 2.29 (DMSO, α = 0 by Table 2), to the printed digits.
        let water = coulomb_radius(8, WATER_ACIDITY).unwrap();
        let dmso = coulomb_radius(8, 0.0).unwrap();
        assert!((water - 1.52).abs() < 0.005, "{water}");
        assert!((dmso - 2.29).abs() < 0.005, "{dmso}");
        // Continuous at the threshold.
        let below = coulomb_radius(8, OXYGEN_ACIDITY_THRESHOLD - 1e-12).unwrap();
        assert!((below - OXYGEN_RADIUS_ANGSTROM).abs() < 1e-11);
        assert_eq!(coulomb_radius(8, -0.1).unwrap_err().code(), "INVALID_INPUT");
    }

    /// Table 3's Bondi column against the workspace's own, independently
    /// transcribed Bondi table (`qemicore_mol::radii`): two transcriptions of
    /// one paper must agree.
    #[test]
    fn the_bondi_column_agrees_with_the_workspace_bondi_table() {
        for z in [1, 6, 7, 8, 9, 14, 15, 16, 17] {
            let here = tabulated_bondi_radius(z).unwrap() * BOHR_PER_ANGSTROM;
            let there = qemicore_mol::radii::van_der_waals(z).unwrap();
            assert!((here - there).abs() < 1e-12, "Z = {z}: {here} vs {there}");
        }
    }

    #[test]
    fn uncovered_elements_are_refused_by_name() {
        for z in [2, 3, 5, 10, 11, 13, 18, 26] {
            let error = cds_radius(z).unwrap_err();
            assert_eq!(error.code(), "UNSUPPORTED");
            assert!(error.to_string().contains("Table 3"));
            assert_eq!(coulomb_radius(z, 0.5).unwrap_err().code(), "UNSUPPORTED");
        }
    }
}
