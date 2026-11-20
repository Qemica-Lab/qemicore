//! Which radius each atom's spheres get, where it came from, and an opt-in
//! fallback for elements SMD's tables do not cover.
//!
//! # The default is refusal
//!
//! SMD defines intrinsic Coulomb radii and CDS (Bondi) radii for H, C, N, O,
//! F, Si, P, S, Cl and Br only (Marenich *et al.* 2009, Table 3), and
//! [`crate::smd`] refuses every other element, because a guessed radius is a
//! different model. That stays the default here:
//! [`ElementPolicy::Refuse`].
//!
//! # The fallback, and its price
//!
//! [`ElementPolicy::Fallback`] admits any element with a vendored van der
//! Waals radius ([`qemicore_mol::radii`]: Bondi, with Mantina and Alvarez
//! where Bondi is silent) and gives it
//!
//! - a Coulomb radius of [`FALLBACK_COULOMB_SCALE`] × r_vdW, the scaling the
//!   crate's own C-PCM cavity uses ([`crate::cavity::DEFAULT_RADIUS_SCALE`]);
//! - a CDS radius of r_vdW + [`crate::smd::SOLVENT_RADIUS_ANGSTROM`], SMD's
//!   own construction for the elements it covers (eq 6 of the paper);
//! - **zero atomic surface tension**, as Table 4 gives every element without
//!   a row (its footnote a), but now as an unknown rather than a fact.
//!
//! The price is stated, not hidden. Every fallback atom carries a widened
//! relative radius uncertainty, [`FALLBACK_RELATIVE_SIGMA`], and a
//! surface-tension uncertainty, [`fallback_tension_sigma`], which
//! [`crate::sensitivity`] turns into named terms of the solvation
//! certificate. Both numbers are measured on SMD's own tables rather than
//! chosen:
//!
//! - [`FALLBACK_RELATIVE_SIGMA`] is the root-mean-square relative difference
//!   between SMD's Coulomb radius and the fallback rule over the ten elements
//!   SMD covers (water's oxygen by eq 16): how far the rule lands from a
//!   fitted SMD radius, on the evidence of the elements where both exist.
//!   [`fallback_relative_deviation`] recomputes it and a test holds the
//!   constant to it.
//! - [`fallback_tension_sigma`] is the root-mean-square of the solvent's own
//!   single-element surface tensions over the same ten elements: the typical
//!   size of the term the fallback sets to zero.
//!
//! Neither number is calibrated against solvation data; they are
//! heuristics, and the certificate labels them so.

use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

use crate::smd::{self, SOLVENT_RADIUS_ANGSTROM, Solvent, WATER_ACIDITY};

/// The elements SMD's Table 3 covers, in atomic-number order.
pub const SMD_ELEMENTS: [u32; 10] = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35];

/// The fallback Coulomb radius is this times the van der Waals radius: the
/// scaling of the crate's C-PCM cavity.
pub const FALLBACK_COULOMB_SCALE: f64 = crate::cavity::DEFAULT_RADIUS_SCALE;

/// Relative standard uncertainty of a fallback Coulomb radius: the RMS
/// relative difference between SMD's Coulomb radii and the fallback rule over
/// [`SMD_ELEMENTS`], rounded to two figures (see the module documentation).
pub const FALLBACK_RELATIVE_SIGMA: f64 = 0.16;

/// What to do with an element SMD's tables do not cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ElementPolicy {
    /// Refuse it, naming the atom: the default and SMD's own behaviour here.
    #[default]
    Refuse,
    /// Give it the fallback radii and the widened uncertainty.
    Fallback,
}

/// Where an atom's radius came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadiusSource {
    /// A scaled van der Waals radius ([`crate::cavity`]).
    VanDerWaals,
    /// SMD Table 3, SMD(aq) column.
    SmdTable,
    /// SMD eq 16 (oxygen, from the solvent's acidity).
    SmdOxygen,
    /// The opt-in fallback of this module.
    Fallback,
    /// SMD18's bromine or iodine radius ([`smd::RadiusTable::Smd18`]).
    Smd18,
}

impl RadiusSource {
    /// Name recorded in provenance.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::VanDerWaals => "van-der-waals",
            Self::SmdTable => "smd-table-3",
            Self::SmdOxygen => "smd-eq-16",
            Self::Fallback => "fallback",
            Self::Smd18 => "smd18",
        }
    }
}

/// The two radii SMD needs for one atom, in Bohr.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtomRadii {
    /// Atomic number.
    pub z: u32,
    /// Radius of the electrostatic (Coulomb) sphere, Bohr.
    pub coulomb: f64,
    /// Radius of the CDS (solvent-accessible) sphere, Bohr.
    pub cds: f64,
    /// Where the radii came from.
    pub source: RadiusSource,
}

fn van_der_waals(z: u32) -> Result<f64> {
    qemicore_mol::radii::van_der_waals(z).ok_or_else(|| QError::Unsupported {
        what: format!("a fallback solvation radius for Z = {z}"),
        hint: Some(
            "the van der Waals table of qemicore_mol::radii stops at radon and has no \
             promethium radius"
                .into(),
        ),
    })
}

/// The fallback Coulomb radius of element `z`, Bohr:
/// [`FALLBACK_COULOMB_SCALE`] × r_vdW.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element with no vendored van der
/// Waals radius.
pub fn fallback_coulomb_radius(z: u32) -> Result<f64> {
    Ok(FALLBACK_COULOMB_SCALE * van_der_waals(z)?)
}

/// The fallback CDS radius of element `z`, Bohr: r_vdW + 0.4 Å.
///
/// # Errors
/// As [`fallback_coulomb_radius`].
pub fn fallback_cds_radius(z: u32) -> Result<f64> {
    Ok(van_der_waals(z)? + SOLVENT_RADIUS_ANGSTROM * BOHR_PER_ANGSTROM)
}

/// SMD's radii for every atom of `mol` in `solvent`, under `policy`.
///
/// # Errors
/// Returns [`QError::Unsupported`] for an element outside SMD's tables under
/// [`ElementPolicy::Refuse`] (SMD's own refusal, naming the atom), or with no
/// van der Waals radius under [`ElementPolicy::Fallback`];
/// [`QError::InvalidInput`] for an empty molecule or an invalid solvent.
pub fn smd_radii(
    mol: &Molecule,
    solvent: &Solvent,
    policy: ElementPolicy,
) -> Result<Vec<AtomRadii>> {
    solvent.validate()?;
    if policy == ElementPolicy::Refuse {
        // SMD's own path: its refusal message and its radii.
        let spheres = smd::coulomb_spheres(mol, solvent)?;
        return mol
            .atoms
            .iter()
            .zip(&spheres)
            .map(|(atom, sphere)| {
                Ok(AtomRadii {
                    z: atom.z,
                    coulomb: sphere.radius,
                    cds: smd::cds_radius(atom.z)? * BOHR_PER_ANGSTROM,
                    source: if atom.z == 8 {
                        RadiusSource::SmdOxygen
                    } else {
                        RadiusSource::SmdTable
                    },
                })
            })
            .collect();
    }
    if mol.atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "molecule".into(),
            message: "SMD needs at least one atom".into(),
        });
    }
    let acidity = solvent.acidity();
    mol.atoms
        .iter()
        .enumerate()
        .map(|(index, atom)| {
            if SMD_ELEMENTS.contains(&atom.z) {
                Ok(AtomRadii {
                    z: atom.z,
                    coulomb: smd::coulomb_radius(atom.z, acidity)? * BOHR_PER_ANGSTROM,
                    cds: smd::cds_radius(atom.z)? * BOHR_PER_ANGSTROM,
                    source: if atom.z == 8 {
                        RadiusSource::SmdOxygen
                    } else {
                        RadiusSource::SmdTable
                    },
                })
            } else {
                let annotate = |error: QError| match error {
                    QError::Unsupported { what, hint } => QError::Unsupported {
                        what: format!("{what} (atom {index})"),
                        hint,
                    },
                    other => other,
                };
                Ok(AtomRadii {
                    z: atom.z,
                    coulomb: fallback_coulomb_radius(atom.z).map_err(annotate)?,
                    cds: fallback_cds_radius(atom.z).map_err(annotate)?,
                    source: RadiusSource::Fallback,
                })
            }
        })
        .collect()
}

/// SMD's radii for every atom of `mol` in `solvent`, with the Coulomb radii
/// of `table`, under `policy` for elements the table does not cover.
///
/// [`smd::RadiusTable::Smd2009`] is [`smd_radii`]. Under
/// [`smd::RadiusTable::Smd18`] bromine and iodine carry
/// [`RadiusSource::Smd18`] and SMD18's Coulomb radii, iodine its Bondi CDS
/// radius ([`smd::cds_radius_in`]), and every other atom is as in
/// [`smd_radii`].
///
/// # Errors
/// As [`smd_radii`].
pub fn smd_radii_in(
    mol: &Molecule,
    solvent: &Solvent,
    policy: ElementPolicy,
    table: smd::RadiusTable,
) -> Result<Vec<AtomRadii>> {
    if table == smd::RadiusTable::Smd2009 {
        return smd_radii(mol, solvent, policy);
    }
    solvent.validate()?;
    if mol.atoms.is_empty() {
        return Err(QError::InvalidInput {
            field: "molecule".into(),
            message: "SMD needs at least one atom".into(),
        });
    }
    let acidity = solvent.acidity();
    let mut radii = Vec::with_capacity(mol.len());
    for (index, atom) in mol.atoms.iter().enumerate() {
        if table.covers(atom.z) {
            radii.push(AtomRadii {
                z: atom.z,
                coulomb: smd::coulomb_radius_in(table, atom.z, acidity)? * BOHR_PER_ANGSTROM,
                cds: smd::cds_radius_in(table, atom.z)? * BOHR_PER_ANGSTROM,
                source: match atom.z {
                    8 => RadiusSource::SmdOxygen,
                    35 | 53 => RadiusSource::Smd18,
                    _ => RadiusSource::SmdTable,
                },
            });
        } else if policy == ElementPolicy::Fallback {
            let annotate = |error: QError| match error {
                QError::Unsupported { what, hint } => QError::Unsupported {
                    what: format!("{what} (atom {index})"),
                    hint,
                },
                other => other,
            };
            radii.push(AtomRadii {
                z: atom.z,
                coulomb: fallback_coulomb_radius(atom.z).map_err(annotate)?,
                cds: fallback_cds_radius(atom.z).map_err(annotate)?,
                source: RadiusSource::Fallback,
            });
        } else {
            // SMD's own refusal, naming the atom.
            return Err(smd::uncovered(Some(index), atom.z));
        }
    }
    Ok(radii)
}

/// The RMS relative difference `(ρ_SMD − ρ_fallback)/ρ_fallback` over
/// [`SMD_ELEMENTS`], oxygen at water's acidity: the evidence behind
/// [`FALLBACK_RELATIVE_SIGMA`].
#[must_use]
pub fn fallback_relative_deviation() -> f64 {
    let mut sum = 0.0;
    for z in SMD_ELEMENTS {
        let smd = smd::coulomb_radius(z, WATER_ACIDITY).unwrap_or(f64::NAN) * BOHR_PER_ANGSTROM;
        let fallback = fallback_coulomb_radius(z).unwrap_or(f64::NAN);
        sum += ((smd - fallback) / fallback).powi(2);
    }
    (sum / SMD_ELEMENTS.len() as f64).sqrt()
}

/// The surface-tension uncertainty of a fallback atom in `solvent`, cal
/// mol⁻¹ Å⁻²: the RMS of the solvent's single-element surface tensions
/// (Table 4 through eq 8, or the water column) over [`SMD_ELEMENTS`].
#[must_use]
pub fn fallback_tension_sigma(solvent: &Solvent) -> f64 {
    let sum: f64 = SMD_ELEMENTS
        .iter()
        .map(|z| solvent.atomic_surface_tension(*z).powi(2))
        .sum();
    (sum / SMD_ELEMENTS.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smd::WATER_DIELECTRIC;
    use qemicore_mol::{Atom, Point};

    fn water() -> Solvent {
        Solvent::Water {
            epsilon: WATER_DIELECTRIC,
        }
    }

    #[test]
    fn the_fallback_sigma_is_the_measured_deviation_of_the_rule_from_smd() {
        let measured = fallback_relative_deviation();
        assert!(
            (measured - FALLBACK_RELATIVE_SIGMA).abs() < 0.005,
            "the rule deviates from SMD's radii by {measured:.4} RMS"
        );
        // Water's single-element tensions: H 48.69, C 129.74, F 38.18, Cl 9.82,
        // S −9.10, Br −8.72 and four zeros (Table 4), RMS 45.73.
        let tension = fallback_tension_sigma(&water());
        assert!((tension - 45.73).abs() < 0.01, "{tension}");
    }

    #[test]
    fn refusal_is_the_default_and_the_fallback_names_its_source() {
        let mol = Molecule::new(
            vec![
                Atom::new("B", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(2.25, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(-1.125, 1.9486, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(-1.125, -1.9486, 0.0)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        assert_eq!(ElementPolicy::default(), ElementPolicy::Refuse);
        let error = smd_radii(&mol, &water(), ElementPolicy::Refuse).unwrap_err();
        assert_eq!(error.code(), "UNSUPPORTED");
        assert!(error.to_string().contains("atom 0"));
        let radii = smd_radii(&mol, &water(), ElementPolicy::Fallback).unwrap();
        assert_eq!(radii[0].source, RadiusSource::Fallback);
        assert_eq!(radii[1].source, RadiusSource::SmdTable);
        let boron = qemicore_mol::radii::van_der_waals(5).unwrap();
        assert!((radii[0].coulomb - 1.2 * boron).abs() < 1e-14);
        assert!((radii[0].cds - boron - 0.4 * BOHR_PER_ANGSTROM).abs() < 1e-14);
        assert!((radii[1].coulomb - 1.20 * BOHR_PER_ANGSTROM).abs() < 1e-14);
        // Covered elements get identical radii under both policies.
        let water_mol = Molecule::new(
            vec![
                Atom::new("O", Point::bohr(0.0, 0.0, 0.0)).unwrap(),
                Atom::new("H", Point::bohr(0.0, 1.43, -1.1)).unwrap(),
                Atom::new("H", Point::bohr(0.0, -1.43, -1.1)).unwrap(),
            ],
            0,
            1,
        )
        .unwrap();
        assert_eq!(
            smd_radii(&water_mol, &water(), ElementPolicy::Refuse).unwrap(),
            smd_radii(&water_mol, &water(), ElementPolicy::Fallback).unwrap()
        );
    }
}
