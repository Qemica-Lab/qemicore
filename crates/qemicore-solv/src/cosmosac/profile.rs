//! COSMO-SAC σ-profiles of a conductor surface: averaging, the
//! hydrogen-bond classes and the three-way split (Bell *et al.* 2020,
//! sections 2.2–2.3, eqs 3–13).
//!
//! [`crate::conductor::sigma_profile`] builds the plain profile with Klamt's
//! averaging. COSMO-SAC 2010 needs two things it does not do: the corrected
//! Lin–Sandler averaging (eq 4, radius `√(a_eff/π)` and `f_decay` on `d²`),
//! and a class for every segment from the bonding of its atom, so that the
//! area can be split into the non-hydrogen-bonding, hydroxyl and
//! other-donor/acceptor profiles with the probability
//! `P_hb(σ) = 1 − exp(−σ²/2σ₀²)` (eqs 10–13). The grid is the one of
//! [`crate::conductor`]: 51 points from −0.025 to 0.025 e/Å².
//!
//! # Bonding
//!
//! Bell *et al.* assign a bond when two nuclei are closer than the sum of
//! their covalent radii (Cordero, carbon 0.76 Å). A hydroxyl O–H bond is
//! 0.96–0.98 Å against a radius sum of 0.97 Å, so the strict criterion is a
//! coin toss on the geometry; [`ProfileSettings::bond_tolerance`] multiplies
//! the radius sum and defaults to 1.2, the bonded fraction
//! `qemicore_mol::validate` uses. Only bonds to hydrogen decide a class
//! here (an oxygen without a hydrogen is "other" whatever it is bonded to),
//! so the tolerance cannot merge heavy atoms into a wrong class.

use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_common::{QError, Result};
use std::f64::consts::PI;

use super::parameters::{Averaging, Class, Parameters};
use crate::conductor::{ConductorSurface, PROFILE_LIMIT, PROFILE_POINTS, PROFILE_STEP};

/// How the profile is cut from the surface (the model's own constants are
/// in [`Parameters`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileSettings {
    /// Factor on the Cordero covalent-radius sum below which two atoms are
    /// bonded. Default 1.2 (module documentation).
    pub bond_tolerance: f64,
    /// Segments smaller than this, Å², are dropped and reported as rejected
    /// area (openCOSMO-RS practice for Gaussian-charge surfaces). Default 0.
    pub min_segment_area: f64,
}

impl Default for ProfileSettings {
    fn default() -> Self {
        Self {
            bond_tolerance: 1.2,
            min_segment_area: 0.0,
        }
    }
}

/// One averaged segment, kept so that the profile can be rebuilt at another
/// σ-scale (the level-transfer uncertainty).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfiledSegment {
    /// The averaged charge density before any σ-scale, e/Å².
    pub sigma: f64,
    /// Area, Å².
    pub area: f64,
    /// Whether the owning atom can hydrogen-bond, and as what: the class the
    /// segment takes if its sign is the right one.
    pub atom_class: AtomClass,
}

/// The hydrogen-bonding role of an atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomClass {
    /// Not O, N, F, nor H on one of them.
    Nhb,
    /// Hydroxyl oxygen (bonded to H).
    HydroxylAcceptor,
    /// Hydrogen bonded to an oxygen.
    HydroxylDonor,
    /// N, F, or O without a hydrogen.
    OtherAcceptor,
    /// Hydrogen bonded to N or F.
    OtherDonor,
}

impl AtomClass {
    /// The class a segment of density `sigma` on this atom takes (Bell
    /// *et al.* section 2.3: acceptors need σ > 0, donors σ < 0).
    #[must_use]
    pub fn segment_class(self, sigma: f64) -> Class {
        match self {
            Self::HydroxylAcceptor if sigma > 0.0 => Class::Oh,
            Self::HydroxylDonor if sigma < 0.0 => Class::Oh,
            Self::OtherAcceptor if sigma > 0.0 => Class::Ot,
            Self::OtherDonor if sigma < 0.0 => Class::Ot,
            _ => Class::Nhb,
        }
    }
}

/// One component of a COSMO-SAC calculation: its cavity and σ-profiles.
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    /// A label for reports.
    pub name: String,
    /// Cavity area `A_i`, Å².
    pub area: f64,
    /// Cavity volume `V_i`, Å³.
    pub volume: f64,
    /// `p(σ)A` on the grid for the classes non-hydrogen-bonding, hydroxyl and
    /// other (in [`Class::ALL`] order), Å². For COSMO-SAC 2002 all area is in
    /// the first.
    pub profiles: [Vec<f64>; 3],
    /// Area whose averaged σ fell outside the grid, Å²: left out of the
    /// profiles and reported, never silently folded in.
    pub out_of_grid: f64,
    /// Area of segments rejected by [`ProfileSettings::min_segment_area`],
    /// Å².
    pub rejected: f64,
    /// The averaged segments, empty for a component read from a tabulated
    /// profile.
    pub segments: Vec<ProfiledSegment>,
}

impl Component {
    /// A component from tabulated profiles (for example a published `.sigma`
    /// file), Å² per grid point in [`Class::ALL`] order.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a grid of the wrong length, a negative or
    /// non-finite entry, or a non-positive area or volume.
    pub fn from_profiles(
        name: &str,
        area: f64,
        volume: f64,
        profiles: [Vec<f64>; 3],
    ) -> Result<Self> {
        if !(area.is_finite() && area > 0.0 && volume.is_finite() && volume > 0.0) {
            return Err(QError::InvalidInput {
                field: "cosmosac.component".into(),
                message: format!(
                    "{name}: area and volume must be positive, got {area} Å² and {volume} Å³"
                ),
            });
        }
        for profile in &profiles {
            if profile.len() != PROFILE_POINTS
                || profile.iter().any(|a| !(a.is_finite() && *a >= 0.0))
            {
                return Err(QError::InvalidInput {
                    field: "cosmosac.component.profiles".into(),
                    message: format!(
                        "{name}: each profile needs {PROFILE_POINTS} finite non-negative areas"
                    ),
                });
            }
        }
        Ok(Self {
            name: name.to_owned(),
            area,
            volume,
            profiles,
            out_of_grid: 0.0,
            rejected: 0.0,
            segments: Vec::new(),
        })
    }

    /// The binned area of all three profiles, Å².
    #[must_use]
    pub fn binned_area(&self) -> f64 {
        self.profiles.iter().flatten().sum()
    }

    /// The same component with every averaged segment σ multiplied by
    /// `scale` and the profiles rebuilt (the level-transfer knob).
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a component without segments (a tabulated
    /// profile cannot be rescaled) or a non-positive scale.
    pub fn rescaled(&self, parameters: &Parameters, scale: f64) -> Result<Self> {
        if self.segments.is_empty() {
            return Err(QError::InvalidInput {
                field: "cosmosac.component.segments".into(),
                message: format!(
                    "{}: a tabulated profile has no segments to rescale",
                    self.name
                ),
            });
        }
        if !(scale.is_finite() && scale > 0.0) {
            return Err(QError::InvalidInput {
                field: "cosmosac.sigma_scale".into(),
                message: format!("must be positive and finite, got {scale}"),
            });
        }
        let (profiles, out_of_grid) = bin(&self.segments, parameters, scale);
        Ok(Self {
            profiles,
            out_of_grid,
            ..self.clone()
        })
    }
}

/// The σ-grid, e/Å².
#[must_use]
pub fn grid() -> Vec<f64> {
    (0..PROFILE_POINTS)
        .map(|i| -PROFILE_LIMIT + i as f64 * PROFILE_STEP)
        .collect()
}

/// The COSMO-SAC component of a neutral molecule's conductor surface, with
/// the averaging, split and σ-scale of `parameters`.
///
/// # Errors
/// [`QError::InvalidInput`] for a charged solute (COSMO-SAC has no ion
/// parameters), an empty surface, bad settings or bad parameters.
pub fn component(
    name: &str,
    surface: &ConductorSurface,
    parameters: &Parameters,
    settings: ProfileSettings,
) -> Result<Component> {
    parameters.validate()?;
    if surface.solute_charge != 0.0 {
        return Err(QError::InvalidInput {
            field: "cosmosac.component".into(),
            message: format!(
                "{name}: charge {}; COSMO-SAC is parameterised for neutral molecules only",
                surface.solute_charge
            ),
        });
    }
    if !(settings.bond_tolerance.is_finite() && settings.bond_tolerance > 0.0) {
        return Err(QError::InvalidInput {
            field: "cosmosac.bond_tolerance".into(),
            message: format!("must be positive, got {}", settings.bond_tolerance),
        });
    }
    if !(settings.min_segment_area.is_finite() && settings.min_segment_area >= 0.0) {
        return Err(QError::InvalidInput {
            field: "cosmosac.min_segment_area".into(),
            message: format!("must be non-negative, got {}", settings.min_segment_area),
        });
    }
    if surface.segments.is_empty() {
        return Err(QError::InvalidInput {
            field: "cosmosac.component".into(),
            message: format!("{name}: the surface has no segments"),
        });
    }
    let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
    let atom_classes = atom_classes(surface, settings.bond_tolerance);
    let areas: Vec<f64> = surface
        .segments
        .iter()
        .map(|s| s.area / per_angstrom2)
        .collect();
    let kept: Vec<bool> = areas
        .iter()
        .map(|a| *a > 0.0 && *a >= settings.min_segment_area)
        .collect();
    let positions: Vec<[f64; 3]> = surface
        .segments
        .iter()
        .map(|s| s.position.map(|c| c / BOHR_PER_ANGSTROM))
        .collect();
    let raw: Vec<f64> = surface
        .segments
        .iter()
        .zip(&areas)
        .map(|(s, a)| s.charge / a)
        .collect();
    let averaged = average(&raw, &areas, &positions, &kept, parameters.averaging);
    let mut rejected = 0.0;
    let mut segments = Vec::with_capacity(areas.len());
    for (k, segment) in surface.segments.iter().enumerate() {
        if !kept[k] {
            rejected += areas[k];
            continue;
        }
        segments.push(ProfiledSegment {
            sigma: averaged[k],
            area: areas[k],
            atom_class: atom_classes[segment.atom],
        });
    }
    let (profiles, out_of_grid) = bin(&segments, parameters, parameters.sigma_scale);
    Ok(Component {
        name: name.to_owned(),
        area: surface.area / per_angstrom2,
        volume: surface.volume / (per_angstrom2 * BOHR_PER_ANGSTROM),
        profiles,
        out_of_grid,
        rejected,
        segments,
    })
}

/// The hydrogen-bonding role of every atom (module documentation).
#[must_use]
pub fn atom_classes(surface: &ConductorSurface, bond_tolerance: f64) -> Vec<AtomClass> {
    let radii = qemicore_mol::radii::cordero();
    let atoms = &surface.atoms;
    let bonded = |i: usize, j: usize| -> bool {
        let (Some(ri), Some(rj)) = (radii.get(atoms[i].z), radii.get(atoms[j].z)) else {
            return false;
        };
        let d2: f64 = (0..3)
            .map(|c| (atoms[i].position[c] - atoms[j].position[c]).powi(2))
            .sum();
        d2.sqrt() < bond_tolerance * (ri + rj)
    };
    (0..atoms.len())
        .map(|i| {
            let neighbours = || (0..atoms.len()).filter(move |&j| j != i && bonded(i, j));
            match atoms[i].z {
                7 | 9 => AtomClass::OtherAcceptor,
                8 => {
                    if neighbours().any(|j| atoms[j].z == 1) {
                        AtomClass::HydroxylAcceptor
                    } else {
                        AtomClass::OtherAcceptor
                    }
                }
                1 => {
                    // The nearest bonded heavy atom decides (an H bonded to
                    // two atoms within tolerance takes the closer one).
                    let nearest = neighbours().filter(|&j| atoms[j].z != 1).min_by(|&a, &b| {
                        distance2(atoms[i].position, atoms[a].position)
                            .total_cmp(&distance2(atoms[i].position, atoms[b].position))
                    });
                    match nearest.map(|j| atoms[j].z) {
                        Some(8) => AtomClass::HydroxylDonor,
                        Some(7 | 9) => AtomClass::OtherDonor,
                        _ => AtomClass::Nhb,
                    }
                }
                _ => AtomClass::Nhb,
            }
        })
        .collect()
}

fn distance2(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|c| (a[c] - b[c]).powi(2)).sum()
}

/// Eqs 3 and 4 over the kept segments; `NaN` for a segment not kept.
fn average(
    raw: &[f64],
    areas: &[f64],
    positions: &[[f64; 3]],
    kept: &[bool],
    averaging: Averaging,
) -> Vec<f64> {
    let (r_av2, f_decay) = match averaging {
        Averaging::None => {
            return raw
                .iter()
                .zip(kept)
                .map(|(s, k)| if *k { *s } else { f64::NAN })
                .collect();
        }
        Averaging::Klamt { radius } => (radius * radius, 1.0),
        Averaging::Hsieh { a_eff, f_decay } => (a_eff / PI, f_decay),
    };
    let n = raw.len();
    (0..n)
        .map(|m| {
            if !kept[m] {
                return f64::NAN;
            }
            let (mut numerator, mut denominator) = (0.0, 0.0);
            for l in (0..n).filter(|&l| kept[l]) {
                let r_n2 = areas[l] / PI;
                let d2 = distance2(positions[m], positions[l]);
                let weight = r_n2 * r_av2 / (r_n2 + r_av2) * (-f_decay * d2 / (r_n2 + r_av2)).exp();
                numerator += raw[l] * weight;
                denominator += weight;
            }
            numerator / denominator
        })
        .collect()
}

/// Eqs 5–13: bin the segments at σ-scale `scale` into the class grids and
/// apply the hydrogen-bonding probability. Returns the profiles and the
/// out-of-grid area.
fn bin(segments: &[ProfiledSegment], parameters: &Parameters, scale: f64) -> ([Vec<f64>; 3], f64) {
    let sigma = grid();
    let mut raw = [
        vec![0.0; PROFILE_POINTS],
        vec![0.0; PROFILE_POINTS],
        vec![0.0; PROFILE_POINTS],
    ];
    let mut out_of_grid = 0.0;
    let split = parameters.splits_profile();
    for segment in segments {
        let s = segment.sigma * scale;
        let class = if split {
            segment.atom_class.segment_class(s)
        } else {
            Class::Nhb
        };
        let offset = (s + PROFILE_LIMIT) / PROFILE_STEP;
        if !(0.0..=(PROFILE_POINTS - 1) as f64).contains(&offset) {
            out_of_grid += segment.area;
            continue;
        }
        let left = grid_index(offset).min(PROFILE_POINTS - 2);
        let weight = (sigma[left + 1] - s) / PROFILE_STEP;
        raw[class.index()][left] += weight * segment.area;
        raw[class.index()][left + 1] += (1.0 - weight) * segment.area;
    }
    if !split {
        return (raw, out_of_grid);
    }
    // Eqs 11–13: hydrogen-bonding area keeps the probability P_hb(σ) of being
    // hydrogen-bonding; the rest joins the non-hydrogen-bonding profile.
    let [mut nhb, oh, ot] = raw;
    let mut oh_out = vec![0.0; PROFILE_POINTS];
    let mut ot_out = vec![0.0; PROFILE_POINTS];
    let two_s0 = 2.0 * parameters.sigma0 * parameters.sigma0;
    for i in 0..PROFILE_POINTS {
        let p_hb = 1.0 - (-sigma[i] * sigma[i] / two_s0).exp();
        nhb[i] += (oh[i] + ot[i]) * (1.0 - p_hb);
        oh_out[i] = oh[i] * p_hb;
        ot_out[i] = ot[i] * p_hb;
    }
    ([nhb, oh_out, ot_out], out_of_grid)
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the caller has checked 0 <= offset <= PROFILE_POINTS - 1"
)]
fn grid_index(offset: f64) -> usize {
    offset.floor() as usize
}
