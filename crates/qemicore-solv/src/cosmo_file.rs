//! The `.cosmo` text format: writing a conductor surface for external
//! COSMO-RS, COSMO-SAC and CPCM-X tools, and reading one back.
//!
//! # The format
//!
//! The plain-text `.cosmo` file of TURBOMOLE, which COSMOtherm, xtb's CPCM-X
//! and the DMol3 variant read by the open COSMO-SAC benchmark (Bell *et al.*
//! 2020) share in substance: `$`-headed data groups, of which a consumer
//! needs `$coord_rad` (atoms and cavity radii), `$cosmo_data` (area and
//! volume) and `$segment_information` (one line per segment: index, atom,
//! position, charge, area, charge density, potential). No published
//! specification was found; the layout written here is the one those
//! programs' files are known to have, described from that knowledge rather
//! than copied from any program's source, and the parser reads what the
//! writer writes. Bell *et al.* call the format "non-standardized" and
//! recompute σ from charge and area rather than trusting the printed column,
//! which is the safe reading for any consumer.
//!
//! # Units, as the format has them
//!
//! - positions (atoms and segments): Bohr;
//! - cavity radii: Å; segment areas: Å²; charge densities: e/Å²;
//! - cavity area: Å²; volume: Å³;
//! - energies: Hartree;
//! - segment potential: `e/Å` ("Å length scale"), the potential in atomic
//!   units times Bohr per Å.
//!
//! `fepsi` is `1.0`: the surface is the conductor's. When the
//! outlying-charge correction of [`crate::outlying`] was applied the segment
//! charges are the corrected ones, `$screening_charge` records the change,
//! and `$cosmo_energy` carries the corrected energies beside the plain ones;
//! otherwise the correction lines repeat the uncorrected values, so nothing
//! is implied that was not done.

use qemicore_common::units::BOHR_PER_ANGSTROM;
use qemicore_common::{QError, Result};
use std::fmt::Write as _;

use crate::conductor::ConductorSurface;

/// One atom of a `.cosmo` file.
#[derive(Debug, Clone, PartialEq)]
pub struct CosmoAtom {
    /// Position, Bohr.
    pub position: [f64; 3],
    /// Element symbol, lower case as the format writes it.
    pub element: String,
    /// Cavity radius, Å.
    pub radius: f64,
}

/// One segment of a `.cosmo` file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosmoSegment {
    /// The atom it belongs to, 1-based as written.
    pub atom: usize,
    /// Position, Bohr.
    pub position: [f64; 3],
    /// Screening charge, e.
    pub charge: f64,
    /// Area, Å².
    pub area: f64,
    /// Charge density as printed, e/Å².
    pub sigma: f64,
    /// Solute potential, e/Å.
    pub potential: f64,
}

/// The `$cosmo_energy` group, Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosmoEnergies {
    /// SCF total energy in the conductor.
    pub total: f64,
    /// Total energy with the outlying-charge correction.
    pub total_corrected: f64,
    /// Dielectric (reaction-field) energy.
    pub dielectric: f64,
    /// Dielectric energy with the outlying-charge correction.
    pub dielectric_corrected: f64,
}

/// The content of a `.cosmo` file.
#[derive(Debug, Clone, PartialEq)]
pub struct CosmoFile {
    /// The `$info` line.
    pub info: String,
    /// `fepsi`: 1 for the conductor.
    pub fepsi: f64,
    /// Points per sphere before switching (`nppa`).
    pub points_per_sphere: usize,
    /// Cavity area, Å².
    pub area: f64,
    /// Cavity volume, Å³.
    pub volume: f64,
    /// The atoms.
    pub atoms: Vec<CosmoAtom>,
    /// `$screening_charge`: the uncorrected sum, the correction, and the
    /// total, e.
    pub screening_charge: [f64; 3],
    /// `$cosmo_energy`.
    pub energies: CosmoEnergies,
    /// The segments.
    pub segments: Vec<CosmoSegment>,
}

impl CosmoFile {
    /// The file content of a conductor surface.
    #[must_use]
    pub fn from_surface(surface: &ConductorSurface, info: &str) -> Self {
        let per_angstrom2 = BOHR_PER_ANGSTROM * BOHR_PER_ANGSTROM;
        let atoms = surface
            .atoms
            .iter()
            .map(|atom| CosmoAtom {
                position: atom.position,
                element: qemicore_mol::element::symbol(atom.z)
                    .map_or_else(|_| format!("x{}", atom.z), str::to_ascii_lowercase),
                radius: atom.radius / BOHR_PER_ANGSTROM,
            })
            .collect();
        let segments = surface
            .segments
            .iter()
            .map(|s| {
                let area = s.area / per_angstrom2;
                CosmoSegment {
                    atom: s.atom + 1,
                    position: s.position,
                    charge: s.charge,
                    area,
                    sigma: s.charge / area,
                    potential: s.potential * BOHR_PER_ANGSTROM,
                }
            })
            .collect();
        let (correction, dielectric_corrected) =
            surface
                .outlying
                .as_ref()
                .map_or((0.0, surface.dielectric_energy), |record| {
                    (
                        record.charges.iter().sum::<f64>() - surface.screening_charge,
                        record.corrected_energy,
                    )
                });
        Self {
            info: info.replace('\n', " "),
            fepsi: 1.0,
            points_per_sphere: surface.points_per_sphere,
            area: surface.area / per_angstrom2,
            volume: surface.volume / (per_angstrom2 * BOHR_PER_ANGSTROM),
            atoms,
            screening_charge: [
                surface.screening_charge,
                correction,
                surface.screening_charge + correction,
            ],
            energies: CosmoEnergies {
                total: surface.total_energy,
                total_corrected: surface.total_energy - surface.dielectric_energy
                    + dielectric_corrected,
                dielectric: surface.dielectric_energy,
                dielectric_corrected,
            },
            segments,
        }
    }

    /// The text of the file.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        // Writing to a String cannot fail; the results are discarded.
        let _ = writeln!(out, "$info");
        let _ = writeln!(out, "info: {}", self.info);
        let _ = writeln!(out, "$cosmo");
        let _ = writeln!(out, "  epsilon=infinity");
        let _ = writeln!(out, "  nppa={}", self.points_per_sphere);
        let _ = writeln!(out, "$cosmo_data");
        let _ = writeln!(out, "  fepsi={:.7}", self.fepsi);
        let _ = writeln!(out, "  nppa={}", self.points_per_sphere);
        let _ = writeln!(out, "  nps={}", self.segments.len());
        let _ = writeln!(out, "  area={:.6}", self.area);
        let _ = writeln!(out, "  volume={:.6}", self.volume);
        let _ = writeln!(out, "$coord_rad");
        let _ = writeln!(
            out,
            "#atom   x                  y                  z             element  radius [A]"
        );
        for (index, atom) in self.atoms.iter().enumerate() {
            let _ = writeln!(
                out,
                "{:5} {:18.14} {:18.14} {:18.14}  {:<7} {:9.5}",
                index + 1,
                atom.position[0],
                atom.position[1],
                atom.position[2],
                atom.element,
                atom.radius
            );
        }
        let _ = writeln!(out, "$screening_charge");
        let _ = writeln!(out, "  cosmo      = {:16.9}", self.screening_charge[0]);
        let _ = writeln!(out, "  correction = {:16.9}", self.screening_charge[1]);
        let _ = writeln!(out, "  total      = {:16.9}", self.screening_charge[2]);
        let _ = writeln!(out, "$cosmo_energy");
        let e = &self.energies;
        let _ = writeln!(out, "  Total energy [a.u.]            = {:20.12}", e.total);
        let _ = writeln!(
            out,
            "  Total energy + OC corr. [a.u.] = {:20.12}",
            e.total_corrected
        );
        let _ = writeln!(
            out,
            "  Total energy corrected [a.u.]  = {:20.12}",
            e.total_corrected
        );
        let _ = writeln!(
            out,
            "  Dielectric energy [a.u.]       = {:20.12}",
            e.dielectric
        );
        let _ = writeln!(
            out,
            "  Diel. energy + OC corr. [a.u.] = {:20.12}",
            e.dielectric_corrected
        );
        let _ = writeln!(out, "$segment_information");
        for line in [
            "# n             - segment number",
            "# atom          - atom associated with segment n",
            "# position      - segment coordinates [a.u.]",
            "# charge        - segment charge (corrected)",
            "# area          - segment area [A**2]",
            "# potential     - solute potential on segment (A length scale)",
            "#",
            "#  n   atom              position (X, Y, Z)                   charge         area        charge/area     potential",
            "#",
            "#",
        ] {
            let _ = writeln!(out, "{line}");
        }
        for (index, s) in self.segments.iter().enumerate() {
            let _ = writeln!(
                out,
                "{:5} {:4} {:18.12} {:18.12} {:18.12} {:17.12} {:15.10} {:17.12} {:17.12}",
                index + 1,
                s.atom,
                s.position[0],
                s.position[1],
                s.position[2],
                s.charge,
                s.area,
                s.sigma,
                s.potential
            );
        }
        let _ = writeln!(out, "$end");
        out
    }

    /// Read a `.cosmo` text.
    ///
    /// Reads the groups this module writes; other groups are skipped, and
    /// `$coord_car` and other per-program additions are ignored.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the line of a malformed entry,
    /// a segment count that disagrees with `nps`, or a missing group.
    #[allow(
        clippy::too_many_lines,
        reason = "one pass over the lines with one arm per data group reads best whole"
    )]
    pub fn parse(text: &str) -> Result<Self> {
        let mut group = String::new();
        let mut file = Self {
            info: String::new(),
            fepsi: f64::NAN,
            points_per_sphere: 0,
            area: f64::NAN,
            volume: f64::NAN,
            atoms: Vec::new(),
            screening_charge: [f64::NAN; 3],
            energies: CosmoEnergies {
                total: f64::NAN,
                total_corrected: f64::NAN,
                dielectric: f64::NAN,
                dielectric_corrected: f64::NAN,
            },
            segments: Vec::new(),
        };
        let mut declared = None;
        for (number, raw) in text.lines().enumerate() {
            let line = raw.trim();
            let bad = |what: &str| QError::InvalidInput {
                field: "cosmo_file".into(),
                message: format!("line {}: {what}: {raw:?}", number + 1),
            };
            if line.is_empty() {
                continue;
            }
            if let Some(name) = line.strip_prefix('$') {
                group = name.split_whitespace().next().unwrap_or("").to_string();
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let number_of = |value: &str| -> Result<f64> {
                value.trim().parse::<f64>().map_err(|_| bad("not a number"))
            };
            let after_equals = || -> Result<&str> {
                line.split_once('=')
                    .map(|(_, v)| v.split_whitespace().next().unwrap_or(""))
                    .ok_or_else(|| bad("expected key=value"))
            };
            match group.as_str() {
                "info" => {
                    file.info = line
                        .strip_prefix("info:")
                        .unwrap_or(line)
                        .trim()
                        .to_string();
                }
                "cosmo_data" => {
                    let (key, value) = line
                        .split_once('=')
                        .ok_or_else(|| bad("expected key=value"))?;
                    match key.trim() {
                        "fepsi" => file.fepsi = number_of(value)?,
                        "nppa" => {
                            file.points_per_sphere =
                                value.trim().parse().map_err(|_| bad("not a count"))?;
                        }
                        "nps" => {
                            declared = Some(
                                value
                                    .trim()
                                    .parse::<usize>()
                                    .map_err(|_| bad("not a count"))?,
                            );
                        }
                        "area" => file.area = number_of(value)?,
                        "volume" => file.volume = number_of(value)?,
                        _ => {}
                    }
                }
                "coord_rad" => {
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() < 6 {
                        return Err(bad("an atom needs index, x, y, z, element and radius"));
                    }
                    file.atoms.push(CosmoAtom {
                        position: [
                            number_of(fields[1])?,
                            number_of(fields[2])?,
                            number_of(fields[3])?,
                        ],
                        element: fields[4].to_string(),
                        radius: number_of(fields[5])?,
                    });
                }
                "screening_charge" => {
                    let value = number_of(after_equals()?)?;
                    match line.split('=').next().unwrap_or("").trim() {
                        "cosmo" => file.screening_charge[0] = value,
                        "correction" => file.screening_charge[1] = value,
                        "total" => file.screening_charge[2] = value,
                        _ => {}
                    }
                }
                "cosmo_energy" => {
                    let value = number_of(after_equals()?)?;
                    let key = line.split('=').next().unwrap_or("").trim();
                    if key.starts_with("Total energy [") {
                        file.energies.total = value;
                    } else if key.starts_with("Total energy + OC") {
                        file.energies.total_corrected = value;
                    } else if key.starts_with("Dielectric energy") {
                        file.energies.dielectric = value;
                    } else if key.starts_with("Diel. energy + OC") {
                        file.energies.dielectric_corrected = value;
                    }
                }
                "segment_information" => {
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() < 9 {
                        return Err(bad("a segment needs nine columns"));
                    }
                    file.segments.push(CosmoSegment {
                        atom: fields[1].parse().map_err(|_| bad("not an atom index"))?,
                        position: [
                            number_of(fields[2])?,
                            number_of(fields[3])?,
                            number_of(fields[4])?,
                        ],
                        charge: number_of(fields[5])?,
                        area: number_of(fields[6])?,
                        sigma: number_of(fields[7])?,
                        potential: number_of(fields[8])?,
                    });
                }
                _ => {}
            }
        }
        let missing = |what: &str| QError::InvalidInput {
            field: "cosmo_file".into(),
            message: format!("the file has no {what}"),
        };
        if file.atoms.is_empty() {
            return Err(missing("$coord_rad atoms"));
        }
        if file.segments.is_empty() {
            return Err(missing("$segment_information segments"));
        }
        if !(file.area.is_finite() && file.volume.is_finite()) {
            return Err(missing("$cosmo_data area and volume"));
        }
        if let Some(count) = declared
            && count != file.segments.len()
        {
            return Err(QError::InvalidInput {
                field: "cosmo_file".into(),
                message: format!(
                    "nps={count} but {} segments are listed",
                    file.segments.len()
                ),
            });
        }
        if let Some(segment) = file
            .segments
            .iter()
            .find(|s| s.atom == 0 || s.atom > file.atoms.len())
        {
            return Err(QError::InvalidInput {
                field: "cosmo_file".into(),
                message: format!(
                    "a segment names atom {} of {}",
                    segment.atom,
                    file.atoms.len()
                ),
            });
        }
        Ok(file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_files_are_refused_by_line() {
        let minimal = "$cosmo_data\n  nps=1\n  area=1.0\n  volume=1.0\n$coord_rad\n    1  0.0 0.0 0.0  h  1.3\n$segment_information\n    1    1  0.0 0.0 1.0  0.01  0.5  0.02  0.1\n";
        let file = CosmoFile::parse(minimal).unwrap();
        assert_eq!(file.segments.len(), 1);
        assert_eq!(file.atoms[0].element, "h");
        let error = CosmoFile::parse(&minimal.replace("0.01", "x")).unwrap_err();
        assert!(error.to_string().contains("line 8"), "{error}");
        let error = CosmoFile::parse(&minimal.replace("nps=1", "nps=2")).unwrap_err();
        assert!(error.to_string().contains("nps=2"));
        let error =
            CosmoFile::parse(&minimal.replace("    1    1  0.0", "    1    2  0.0")).unwrap_err();
        assert!(error.to_string().contains("atom 2"));
        assert_eq!(
            CosmoFile::parse("$info\ninfo: nothing\n")
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
}
